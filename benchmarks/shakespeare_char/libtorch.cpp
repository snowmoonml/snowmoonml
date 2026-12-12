#include <torch/torch.h>
#include <torch/version.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <utility>
#include <vector>

using torch::Tensor;
using Clock = std::chrono::steady_clock;
constexpr int layers = 6, heads = 6, width = 384, context = 256, vocabulary = 65, batch = 64;
const auto gpu = torch::TensorOptions().device(torch::kCUDA);
const auto cpu = torch::TensorOptions().dtype(torch::kFloat32);

Tensor read_tensor(std::ifstream& file, at::IntArrayRef shape) {
    auto tensor = torch::empty(shape, cpu);
    file.read(reinterpret_cast<char*>(tensor.data_ptr<float>()), tensor.numel() * sizeof(float));
    TORCH_CHECK(file, "truncated Shakespeare fixture");
    return tensor.to(gpu.device());
}

using Batch = std::pair<Tensor, Tensor>;

Batch read_batch(std::ifstream& file) {
    auto input = read_tensor(file, {batch, context}).to(torch::kLong) - 1;
    auto target = read_tensor(file, {batch, context}).to(torch::kLong) - 1;
    return {input, target};
}

struct Block {
    Tensor attention_gain, qkv, project, feed_gain, expand, contract;

    Tensor forward(Tensor x, const Tensor& mask) const {
        const auto size = x.size(0);
        const auto normalized = torch::layer_norm(x, {width}, attention_gain, {}, 1e-5);
        const auto components = torch::linear(normalized, qkv)
            .reshape({size, context, 3, heads, width / heads}).permute({2, 0, 3, 1, 4});
        const auto q = components[0], k = components[1], v = components[2];
        const auto scores = torch::matmul(q, k.transpose(-1, -2)) / std::sqrt(width / heads);
        const auto weights = scores.masked_fill(mask, -std::numeric_limits<float>::infinity()).softmax(-1);
        const auto merged = torch::matmul(weights, v).transpose(1, 2).reshape({size, context, width});
        x = x + torch::linear(merged, project);
        const auto feed = torch::layer_norm(x, {width}, feed_gain, {}, 1e-5);
        return x + torch::linear(torch::gelu(torch::linear(feed, expand), "none"), contract);
    }
};

struct Model {
    Tensor tokens, positions, final_gain, position_ids, mask;
    std::vector<Tensor> decay, no_decay, parameters;
    std::vector<Block> blocks;

    Tensor weight(std::ifstream& file, at::IntArrayRef shape) {
        auto value = read_tensor(file, shape).set_requires_grad(true);
        (shape.size() > 1 ? decay : no_decay).push_back(value);
        parameters.push_back(value);
        return value;
    }

    explicit Model(std::ifstream& file) {
        tokens = weight(file, {vocabulary, width});
        positions = weight(file, {context, width});
        final_gain = weight(file, {width});
        for (int i = 0; i < layers; ++i) {
            blocks.push_back({weight(file, {width}), weight(file, {3 * width, width}),
                weight(file, {width, width}), weight(file, {width}),
                weight(file, {4 * width, width}), weight(file, {width, 4 * width})});
        }
        position_ids = torch::arange(context, gpu.dtype(torch::kLong));
        mask = torch::ones({context, context}, gpu.dtype(torch::kBool)).triu(1);
    }

    Tensor loss(const Batch& data, int start, int size) const {
        auto x = torch::embedding(tokens, data.first.narrow(0, start, size)) + torch::embedding(positions, position_ids);
        for (const auto& block : blocks) x = block.forward(x, mask);
        const auto scores = torch::linear(torch::layer_norm(x, {width}, final_gain, {}, 1e-5), tokens);
        return torch::nn::functional::cross_entropy(scores.reshape({-1, vocabulary}),
            data.second.narrow(0, start, size).reshape({-1}));
    }
};

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

int main(int argc, char** argv) {
    TORCH_CHECK(argc == 5 && torch::cuda::is_available(), "expected fixture, updates, microbatch, validation batches, and CUDA");
    const int steps = std::stoi(argv[2]), microbatch = std::stoi(argv[3]), eval_batches = std::stoi(argv[4]);
    TORCH_CHECK(steps > 0 && microbatch > 0 && batch % microbatch == 0 && eval_batches > 0, "invalid benchmark dimensions");
    torch::set_num_threads(1);
    std::ifstream fixtures(argv[1], std::ios::binary);
    Model model(fixtures);
    const auto options = torch::optim::AdamWOptions(0.001).betas({0.9, 0.99});
    torch::optim::AdamW decay(model.decay, torch::optim::AdamWOptions(options).weight_decay(0.1));
    torch::optim::AdamW no_decay(model.no_decay, torch::optim::AdamWOptions(options).weight_decay(0));
    std::vector<Batch> validation;
    for (int i = 0; i < eval_batches; ++i) validation.push_back(read_batch(fixtures));
    std::cout << std::fixed << std::setprecision(8) << "LibTorch " << TORCH_VERSION << " float32 dropout 0\n";
    auto evaluate = [&](int step) {
        torch::NoGradGuard guard;
        const auto start = Clock::now();
        double sum = 0;
        for (const auto& data : validation) {
            for (int row = 0; row < batch; row += microbatch) sum += model.loss(data, row, microbatch).item<float>();
        }
        const double mean = sum * microbatch / (eval_batches * batch);
        TORCH_CHECK(std::isfinite(mean), "non-finite validation loss");
        std::cout << "Validation " << step << " | loss " << mean << " | " << seconds(start)
                  << " s | " << eval_batches << " batches of " << batch << std::endl;
    };
    evaluate(0);
    double elapsed = 0;
    for (int step = 1; step <= steps; ++step) {
        const auto start = Clock::now();
        const auto data = read_batch(fixtures);
        decay.zero_grad();
        no_decay.zero_grad();
        double train = 0;
        for (int row = 0; row < batch; row += microbatch) {
            auto loss = model.loss(data, row, microbatch) * (double(microbatch) / batch);
            train += loss.item<float>();
            loss.backward();
        }
        const double norm = torch::nn::utils::clip_grad_norm_(model.parameters, 1);
        const double lr = 0.001 * step / 101;
        for (auto* optimizer : {&decay, &no_decay}) {
            for (auto& group : optimizer->param_groups()) {
                static_cast<torch::optim::AdamWOptions&>(group.options()).lr(lr);
            }
            optimizer->step();
        }
        torch::cuda::synchronize();
        elapsed += seconds(start);
        TORCH_CHECK(std::isfinite(train) && std::isfinite(norm), "non-finite training loss or gradient norm");
        std::cout << "Step " << step << "/" << steps << " | train " << train
                  << " | grad norm " << norm << " | lr " << lr << std::endl;
    }
    TORCH_CHECK(fixtures.peek() == std::char_traits<char>::eof(), "extra fixture data");
    evaluate(steps);
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(0);
    const int tokens = steps * batch * context;
    std::cout << "Training | " << tokens << " tokens | " << elapsed << " s | " << tokens / elapsed
              << " tokens/s | peak allocated " << stats.allocated_bytes[0].peak
              << " bytes | peak reserved " << stats.reserved_bytes[0].peak << " bytes\n";
}
