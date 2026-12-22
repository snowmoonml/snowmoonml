// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#include <torch/torch.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using torch::Tensor;
namespace F = torch::nn::functional;

constexpr int64_t dense_features = 13, width = 16, slots = 6;
constexpr std::array<int64_t, 4> table_sizes{53, 127, 257, 521};
constexpr int64_t fields = table_sizes.size() + 1;
constexpr int64_t interactions = fields * (fields - 1) / 2;
constexpr char fixture_header[] = "SMDLRM1\n", reference_header[] = "SMDLRM_REF1\n";
constexpr char variable_fixture_header[] = "SMDLRM2\n";

int64_t read_count(std::istream& input, uint32_t limit) {
    uint32_t count = 0;
    input.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (!input || count == 0 || count > limit) throw std::runtime_error("invalid DLRM fixture count");
    return count;
}

Tensor read_tensor(std::istream& input, at::IntArrayRef shape) {
    auto value = torch::empty(shape, torch::kFloat32);
    input.read(reinterpret_cast<char*>(value.data_ptr<float>()), value.numel() * sizeof(float));
    if (!input) throw std::runtime_error("truncated DLRM fixture");
    return value;
}

void write_tensor(std::ostream& output, const Tensor& tensor) {
    auto value = tensor.detach().cpu().contiguous();
    output.write(reinterpret_cast<const char*>(value.data_ptr<float>()), value.numel() * sizeof(float));
    if (!output) throw std::runtime_error("could not write DLRM reference tensor");
}

std::vector<Tensor> parameters(std::istream& input, const torch::Device& device) {
    std::vector<std::vector<int64_t>> shapes{
        {32, dense_features}, {32}, {width, 32}, {width},
        {32, width + interactions}, {32}, {1, 32}, {1},
    };
    for (auto size : table_sizes) shapes.push_back({size, width});
    std::vector<Tensor> weights;
    for (const auto& shape : shapes) weights.push_back(read_tensor(input, shape).to(device).requires_grad_(true));
    return weights;
}

Tensor pool(std::istream& input, const Tensor& weight, int64_t batch) {
    auto padded = read_tensor(input, {batch, slots}).to(torch::kLong);
    auto present = padded.ne(0);
    auto offsets = torch::cat({torch::zeros({1}, torch::kLong), present.sum(1).cumsum(0)});
    auto ids = padded.masked_select(present) - 1;
    return F::embedding_bag(ids.to(weight.device()), weight, F::EmbeddingBagFuncOptions()
        .offsets(offsets.to(weight.device())).mode(torch::kSum).include_last_offset(true));
}

void run(std::istream& input, std::ostream& output, const torch::Device& device) {
    std::string header(sizeof(fixture_header) - 1, '\0');
    input.read(header.data(), header.size());
    const bool variable = header == variable_fixture_header;
    if (!variable && header != fixture_header) throw std::runtime_error("unknown DLRM fixture");
    output << reference_header;

    const auto weights = parameters(input, device);
    torch::optim::AdamW optimizer(weights, torch::optim::AdamWOptions(0.001).eps(1e-4));
    const auto updates = variable ? read_count(input, 1024) : 2;
    for (int64_t update = 1; update <= updates; ++update) {
        const auto batch = variable ? read_count(input, 4096) : 64;
        optimizer.zero_grad();
        auto dense = read_tensor(input, {batch, dense_features}).to(device);
        auto targets = read_tensor(input, {batch, 1}).to(device);
        auto projected = torch::linear(torch::linear(dense, weights[0], weights[1]).relu(), weights[2], weights[3]).relu();
        std::vector<Tensor> features{projected};
        write_tensor(output, projected);
        for (size_t field = 0; field < table_sizes.size(); ++field) {
            features.push_back(pool(input, weights[8 + field], batch));
            write_tensor(output, features.back());
        }
        auto stacked = torch::stack(features, 1);
        auto products = torch::bmm(stacked, stacked.transpose(1, 2));
        std::vector<Tensor> combined{projected};
        for (int64_t row = 1; row < fields; ++row) {
            for (int64_t col = 0; col < row; ++col) {
                auto dot = products.select(1, row).slice(1, col, col + 1);
                write_tensor(output, dot);
                combined.push_back(dot);
            }
        }
        auto hidden = torch::linear(torch::cat(combined, 1), weights[4], weights[5]);
        auto logits = torch::linear(hidden.relu(), weights[6], weights[7]);
        auto loss = F::binary_cross_entropy_with_logits(logits, targets);
        auto value = loss.item<float>();
        if (!std::isfinite(value)) throw std::runtime_error("non-finite reference loss");
        write_tensor(output, hidden);
        write_tensor(output, logits);
        write_tensor(output, loss);
        loss.backward();
        optimizer.step();

        for (const auto& parameter : weights) {
            const auto& state = static_cast<const torch::optim::AdamWParamState&>(
                *optimizer.state().at(parameter.unsafeGetTensorImpl()));
            if (state.step() != update) throw std::runtime_error("wrong reference optimizer step");
            write_tensor(output, parameter.grad());
            write_tensor(output, parameter);
            write_tensor(output, state.exp_avg());
            write_tensor(output, state.exp_avg_sq());
        }
        std::cout << device << " update " << update << " | loss " << std::setprecision(9) << value << '\n';
    }
    if (input.peek() != std::istream::traits_type::eof()) throw std::runtime_error("unexpected trailing DLRM fixture data");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4 || (std::string(argv[3]) != "cpu" && std::string(argv[3]) != "cuda")) {
            throw std::runtime_error("usage: dlrm-reference FIXTURE SNAPSHOT cpu|cuda");
        }
        torch::set_num_threads(1);
        torch::set_num_interop_threads(1);
        at::globalContext().setAllowTF32CuBLAS(false);
        std::ifstream input(argv[1], std::ios::binary);
        std::ofstream output(argv[2], std::ios::binary);
        if (!input || !output) throw std::runtime_error("could not open DLRM input or output");
        std::cout << "LibTorch " << TORCH_VERSION << '\n';
        run(input, output, torch::Device(argv[3]));
        output.close();
        if (!output) throw std::runtime_error("could not close DLRM reference snapshot");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
