// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#include <torch/torch.h>
#include <torch/version.h>
#include <ATen/Context.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>
#include "reference_matmul.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using torch::Tensor;
using Clock = std::chrono::steady_clock;
constexpr int layers = 6, heads = 6, width = 384, vocabulary = 65, batch = 64;
const auto gpu = torch::TensorOptions().device(torch::kCUDA);
const auto cpu = torch::TensorOptions().dtype(torch::kFloat32);

extern "C" cudaError_t shakespeare_dropout(float*, const float*, std::int64_t, std::uint32_t, cudaStream_t);
extern "C" cudaError_t cudaProfilerStart();
extern "C" cudaError_t cudaProfilerStop();

struct IndexedDropout : torch::autograd::Function<IndexedDropout> {
    static Tensor apply_mask(const Tensor& input, std::int64_t seed) {
        const auto source = input.contiguous();
        auto output = torch::empty(source.sizes(), source.options());
        C10_CUDA_CHECK(shakespeare_dropout(output.data_ptr<float>(), source.data_ptr<float>(), source.numel(),
            static_cast<std::uint32_t>(seed), c10::cuda::getCurrentCUDAStream().stream()));
        return output;
    }

    static Tensor forward(torch::autograd::AutogradContext* context, Tensor input, std::int64_t seed) {
        context->saved_data["seed"] = seed;
        return apply_mask(input, seed);
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* context,
                                                     torch::autograd::variable_list gradients) {
        return {apply_mask(gradients[0], context->saved_data["seed"].toInt()), Tensor{}};
    }
};

Tensor read_tensor(std::ifstream& file, at::IntArrayRef shape) {
    auto tensor = torch::empty(shape, cpu);
    file.read(reinterpret_cast<char*>(tensor.data_ptr<float>()), tensor.numel() * sizeof(float));
    TORCH_CHECK(file, "truncated Shakespeare fixture");
    return tensor.to(gpu.device());
}

void dump_tensor(std::ostream& file, const Tensor& value) {
    const auto host = value.detach().cpu().contiguous();
    TORCH_CHECK(host.scalar_type() == torch::kFloat32, "expected a float32 step snapshot");
    file.write(reinterpret_cast<const char*>(host.data_ptr<float>()), host.numel() * sizeof(float));
    TORCH_CHECK(file, "could not write the step snapshot");
}

double clip_global_norm(const std::vector<Tensor>& parameters, double max_norm) {
    torch::NoGradGuard guard;
    std::vector<Tensor> gradients, norms;
    for (const auto& parameter : parameters) {
        const auto& gradient = parameter.grad();
        if (gradient.defined()) {
            gradients.push_back(gradient);
            norms.push_back(gradient.norm(2));
        }
    }
    if (norms.empty()) return 0;
    const double norm = torch::stack(norms).norm(2).item<double>();
    TORCH_CHECK(std::isfinite(norm), "non-finite gradient norm");
    if (norm > max_norm) {
        const double scale = max_norm / norm;
        for (auto& gradient : gradients) gradient.mul_(scale);
    }
    return norm;
}

using Batch = std::pair<Tensor, Tensor>;

Batch read_batch(std::ifstream& file, int context) {
    auto input = read_tensor(file, {batch, context}).to(torch::kLong) - 1;
    auto target = read_tensor(file, {batch, context}).to(torch::kLong) - 1;
    return {input, target};
}

struct DropoutMasks {
    std::uint64_t state = 1339;

    Tensor apply(const Tensor& input) {
        constexpr std::uint64_t modulus = 2147483647, range = 1ULL << 32;
        state = state * 48271 % modulus;
        const auto seed = static_cast<std::int64_t>((static_cast<double>(state) / modulus) * range);
        return IndexedDropout::apply(input, seed);
    }
};

Tensor projection(const Tensor& input, const Tensor& weight, bool bf16) {
    if (!bf16) return torch::linear(input, weight);
    auto shape = input.sizes().vec();
    shape.back() = weight.size(0);
    return shakespeare::Bf16Product::apply(input.reshape({-1, weight.size(1)}), weight.transpose(0, 1)).reshape(shape);
}

Tensor attention_product(const Tensor& left, const Tensor& right, bool bf16) {
    return bf16 ? shakespeare::Bf16Product::apply(left, right) : torch::matmul(left, right);
}

struct Block {
    Tensor attention_gain, qkv, project, feed_gain, expand, contract;

    static Tensor attend(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& mask,
                         DropoutMasks* dropout, bool bf16, bool flash) {
        if (flash) {
            return at::scaled_dot_product_attention(q.to(torch::kBFloat16), k.to(torch::kBFloat16),
                v.to(torch::kBFloat16), std::nullopt, 0.0, true).to(q.scalar_type());
        }
        const auto scores = attention_product(q, k.transpose(-1, -2), bf16) / std::sqrt(width / heads);
        auto weights = scores.masked_fill(mask, -std::numeric_limits<float>::infinity()).softmax(-1);
        if (dropout) weights = dropout->apply(weights);
        return attention_product(weights, v, bf16);
    }

    Tensor forward(Tensor x, const Tensor& mask, DropoutMasks* dropout, bool bf16, bool flash) const {
        const auto size = x.size(0);
        const auto context = x.size(1);
        const auto normalized = torch::layer_norm(x, {width}, attention_gain, {}, 1e-5);
        const auto components = projection(normalized, qkv, bf16)
            .reshape({size, context, 3, heads, width / heads}).permute({2, 0, 3, 1, 4});
        const auto q = components[0], k = components[1], v = components[2];
        const auto merged = attend(q, k, v, mask, dropout, bf16, flash)
            .transpose(1, 2).reshape({size, context, width});
        auto attention = projection(merged, project, bf16);
        x = x + (dropout ? dropout->apply(attention) : attention);
        const auto feed = torch::layer_norm(x, {width}, feed_gain, {}, 1e-5);
        auto residual = projection(torch::gelu(projection(feed, expand, bf16), "none"), contract, bf16);
        return x + (dropout ? dropout->apply(residual) : residual);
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

    explicit Model(std::ifstream& file, int context) {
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

    Tensor loss(const Batch& data, int start, int size, DropoutMasks* dropout = nullptr, bool bf16 = false,
                std::ostream* snapshot = nullptr, bool flash = false) const {
        auto x = torch::embedding(tokens, data.first.narrow(0, start, size)) + torch::embedding(positions, position_ids);
        if (dropout) x = dropout->apply(x);
        for (const auto& block : blocks) x = block.forward(x, mask, dropout, bf16, flash);
        const auto scores = torch::linear(torch::layer_norm(x, {width}, final_gain, {}, 1e-5), tokens);
        if (snapshot) dump_tensor(*snapshot, scores);
        return torch::nn::functional::cross_entropy(scores.reshape({-1, vocabulary}),
            data.second.narrow(0, start, size).reshape({-1}));
    }
};

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

double learning_rate(int completed) {
    if (completed < 100) return 0.001 * (completed + 1) / 101;
    return 0.0001 + 0.0009 * 0.5 * (1 + std::cos(std::acos(-1) * (completed - 100) / 4900));
}

namespace allocator = c10::cuda::CUDACachingAllocator;

void report_memory(const char* phase, const char* point) {
    const auto stats = allocator::getDeviceStats(0);
    const auto& requested = stats.requested_bytes[0];
    const auto& allocated = stats.allocated_bytes[0];
    const auto& reserved = stats.reserved_bytes[0];
    std::cout << "Memory | " << phase << " | " << point << " | requested " << requested.current
              << " | allocated " << allocated.current << " | reserved " << reserved.current
              << " | cached " << reserved.current - allocated.current << " bytes\n";
    if (std::string_view(point) == "end") {
        std::cout << "Watermarks | " << phase << " | requested " << requested.peak
                  << " | allocated " << allocated.peak << " | reserved " << reserved.peak << " bytes\n";
    }
}

int main(int argc, char** argv) {
    TORCH_CHECK(argc >= 5 && argc <= 7 && torch::cuda::is_available(),
        "expected fixture, updates, microbatch, validation batches, [dropout] [bfloat16] or [flash-bfloat16], and CUDA");
    std::optional<DropoutMasks> dropout;
    bool bf16 = false, flash = false;
    for (int index = 5; index < argc; ++index) {
        const std::string option = argv[index];
        if (option == "dropout" && !dropout) dropout.emplace();
        else if (option == "bfloat16" && !bf16) bf16 = true;
        else if (option == "flash-bfloat16" && !bf16) bf16 = flash = true;
        else TORCH_CHECK(false, "unexpected benchmark option ", option);
    }
    TORCH_CHECK(!flash || !dropout, "the FlashAttention comparison requires zero dropout");
    if (flash) {
        auto& settings = at::globalContext();
        settings.setSDPUseFlash(true);
        settings.setSDPUseMath(false);
        settings.setSDPUseMemEfficient(false);
        settings.setSDPUseCuDNN(false);
        settings.setSDPUseOverrideable(false);
    }
    const int steps = std::stoi(argv[2]), microbatch = std::stoi(argv[3]), eval_batches = std::stoi(argv[4]);
    const auto* context_override = std::getenv("SNOWMOON_CHAR_CONTEXT");
    const std::string context_text = context_override ? context_override : "256";
    std::size_t digits = 0;
    const int context = std::stoi(context_text, &digits);
    TORCH_CHECK(digits == context_text.size() && context > 0, "expected positive integer context");
    TORCH_CHECK(steps >= 0 && steps <= 5000 && microbatch > 0 && batch % microbatch == 0 && eval_batches > 0,
        "invalid benchmark dimensions");
    torch::set_num_threads(1);
    const auto* snapshot_path = std::getenv("SNOWMOON_CHAR_STEP_SNAPSHOT");
    std::ofstream snapshot;
    if (snapshot_path) {
        TORCH_CHECK(steps > 0 && !bf16, "step snapshot requires FP32 training");
        snapshot.open(snapshot_path, std::ios::binary);
        TORCH_CHECK(snapshot, "could not open the step snapshot");
    }
    std::ifstream fixtures(argv[1], std::ios::binary);
    Model model(fixtures, context);
    const auto options = torch::optim::AdamWOptions(0.001).betas({0.9, 0.99});
    torch::optim::AdamW decay(model.decay, torch::optim::AdamWOptions(options).weight_decay(0.1));
    torch::optim::AdamW no_decay(model.no_decay, torch::optim::AdamWOptions(options).weight_decay(0));
    std::vector<Batch> validation;
    for (int i = 0; i < eval_batches; ++i) validation.push_back(read_batch(fixtures, context));
    std::cout << std::fixed << std::setprecision(8) << "LibTorch " << TORCH_VERSION
              << " float32 storage dropout " << (dropout ? "0.2" : "0")
              << " matmul " << (bf16 ? "BF16" : "FP32") << " context " << context
              << " | training attention " << (flash ? "FlashAttention SDPA" : "eager")
              << " | FP32 eager validation" << std::endl;
    const bool phase_memory = std::getenv("SNOWMOON_CHAR_PHASE_MEMORY") != nullptr;
    auto begin_memory = [&](const char* phase) {
        if (!phase_memory) return;
        allocator::resetPeakStats(0);
        report_memory(phase, "start");
    };
    auto end_memory = [&](const char* phase) {
        if (phase_memory) report_memory(phase, "end");
    };
    auto evaluate = [&](int step) {
        torch::NoGradGuard guard;
        const char* phase = step ? "validation_with_training_state" : "initial_validation";
        begin_memory(phase);
        const auto start = Clock::now();
        double sum = 0;
        for (const auto& data : validation) {
            for (int row = 0; row < batch; row += microbatch) sum += model.loss(data, row, microbatch).item<float>();
        }
        const double mean = sum * microbatch / (eval_batches * batch);
        TORCH_CHECK(std::isfinite(mean), "non-finite validation loss");
        std::cout << "Validation " << step << " | loss " << mean << " | " << seconds(start)
                  << " s | " << eval_batches << " batches of " << batch << std::endl;
        end_memory(phase);
    };
    evaluate(0);
    if (steps == 0) {
        TORCH_CHECK(fixtures.peek() == std::char_traits<char>::eof(), "extra fixture data");
        return 0;
    }
    double elapsed = 0;
    const char* profile_flag = std::getenv("SNOWMOON_CHAR_PROFILE");
    const bool profile = profile_flag && std::string(profile_flag) == "1";
    for (int step = 1; step <= steps; ++step) {
        if (step == 2) begin_memory("warmed_training");
        auto* capture = snapshot_path && step == steps ? &snapshot : nullptr;
        if (profile && step == 2) C10_CUDA_CHECK(cudaProfilerStart());
        const auto start = Clock::now();
        const auto data = read_batch(fixtures, context);
        decay.zero_grad();
        no_decay.zero_grad();
        if (capture) {
            for (const auto& parameter : model.parameters) dump_tensor(*capture, parameter);
        }
        double train = 0;
        for (int row = 0; row < batch; row += microbatch) {
            auto loss = model.loss(data, row, microbatch, dropout ? &*dropout : nullptr, bf16, capture, flash)
                * (double(microbatch) / batch);
            train += loss.item<float>();
            loss.backward();
        }
        const double norm = clip_global_norm(model.parameters, 1);
        const double lr = learning_rate(step - 1);
        for (auto* optimizer : {&decay, &no_decay}) {
            for (auto& group : optimizer->param_groups()) {
                static_cast<torch::optim::AdamWOptions&>(group.options()).lr(lr);
            }
            optimizer->step();
        }
        if (capture) {
            for (const auto& parameter : model.parameters) {
                const auto& optimizer = parameter.dim() > 1 ? decay : no_decay;
                const auto& state = static_cast<const torch::optim::AdamWParamState&>(
                    *optimizer.state().at(parameter.unsafeGetTensorImpl()));
                TORCH_CHECK(state.step() == step, "unexpected AdamW step");
                dump_tensor(snapshot, parameter.grad());
                dump_tensor(snapshot, parameter);
                dump_tensor(snapshot, state.exp_avg());
                dump_tensor(snapshot, state.exp_avg_sq());
            }
            snapshot.close();
            TORCH_CHECK(snapshot, "could not finish the step snapshot");
        }
        torch::cuda::synchronize();
        elapsed += seconds(start);
        if (profile && step == 2) C10_CUDA_CHECK(cudaProfilerStop());
        TORCH_CHECK(std::isfinite(train) && std::isfinite(norm), "non-finite training loss or gradient norm");
        std::cout << "Step " << step << "/" << steps << " | train " << train
                  << " | grad norm " << norm << " | lr " << lr << std::endl;
    }
    if (steps > 1) end_memory("warmed_training");
    TORCH_CHECK(fixtures.peek() == std::char_traits<char>::eof(), "extra fixture data");
    evaluate(steps);
    if (phase_memory) return 0;
    const auto stats = allocator::getDeviceStats(0);
    const auto tokens = static_cast<std::int64_t>(steps) * batch * context;
    std::cout << "Training | " << tokens << " tokens | " << elapsed << " s | " << tokens / elapsed
              << " tokens/s | peak allocated " << stats.allocated_bytes[0].peak
              << " bytes | peak reserved " << stats.reserved_bytes[0].peak << " bytes\n";
}
