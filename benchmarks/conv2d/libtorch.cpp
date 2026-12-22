// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#include <torch/torch.h>

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

torch::Tensor read(std::istream& stream, at::IntArrayRef shape) {
    auto value = torch::empty(shape, torch::kFloat32);
    stream.read(reinterpret_cast<char*>(value.data_ptr<float>()), value.numel() * sizeof(float));
    if (!stream) throw std::runtime_error("truncated CNN fixture");
    return value;
}

void write(std::ostream& stream, const torch::Tensor& value) {
    const auto packed = value.detach().contiguous();
    stream.write(reinterpret_cast<const char*>(packed.data_ptr<float>()), packed.numel() * sizeof(float));
    if (!stream) throw std::runtime_error("could not write CNN reference");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string mode = argc == 4 ? argv[3] : "";
        if (argc != 3 && (argc != 4 || (mode != "pool" && mode != "depthwise" && mode != "depthwise-direct"))) {
            throw std::runtime_error("usage: conv2d-reference FIXTURE OUTPUT [pool|depthwise|depthwise-direct]");
        }
        const bool pooled = mode == "pool";
        const bool grouped = mode == "depthwise" || mode == "depthwise-direct";
        const int64_t depth_channels = mode == "depthwise" ? 8 : 4;
        const int64_t features_count = pooled ? 64 : 784;
        torch::set_num_threads(1);
        torch::set_num_interop_threads(1);
        std::ifstream fixture(argv[1], std::ios::binary);
        std::ofstream output(argv[2], std::ios::binary);
        if (!fixture || !output) throw std::runtime_error("could not open CNN fixture or output");
        std::vector<torch::Tensor> parameters{
            read(fixture, {4, 3, 5, 1}), read(fixture, {4}),
        };
        if (grouped) {
            parameters.push_back(read(fixture, {depth_channels, 3, 3, 1}));
            parameters.push_back(read(fixture, {depth_channels}));
            parameters.push_back(read(fixture, {4, 1, 1, depth_channels}));
            parameters.push_back(read(fixture, {4}));
        }
        parameters.push_back(read(fixture, {10, features_count}));
        parameters.push_back(read(fixture, {10}));
        for (auto& parameter : parameters) parameter.requires_grad_(true);
        auto input = read(fixture, {8, 28, 28, 1}).requires_grad_(true);
        const auto labels = read(fixture, {8}).to(torch::kLong) - 1;
        torch::optim::AdamW optimizer(parameters, torch::optim::AdamWOptions(0.001).eps(1e-4));
        auto features = torch::conv2d(input.permute({0, 3, 1, 2}), parameters[0].permute({0, 3, 1, 2}),
                                      parameters[1], {2, 2}, {1, 2}).relu();
        if (pooled) {
            features = torch::max_pool2d(features, {3, 3}, {2, 2}, {1, 1});
            features = torch::avg_pool2d(features, {3, 3}, {2, 2}, {1, 1}, false, false);
        }
        if (grouped) {
            features = torch::conv2d(features, parameters[2].permute({0, 3, 1, 2}), parameters[3],
                                     {1, 1}, {1, 1}, {1, 1}, 4).relu();
            features = torch::conv2d(features, parameters[4].permute({0, 3, 1, 2}), parameters[5]).relu();
        }
        const auto classifier = parameters.size() - 2;
        auto logits = torch::linear(features.permute({0, 2, 3, 1}).reshape({8, features_count}),
                                    parameters[classifier], parameters[classifier + 1]);
        auto loss = torch::nn::functional::cross_entropy(logits, labels);
        loss.backward();
        optimizer.step();
        write(output, loss);
        write(output, logits);
        write(output, input.grad());
        for (const auto& parameter : parameters) {
            write(output, parameter.grad());
            write(output, parameter);
        }
        output.close();
        if (!output) throw std::runtime_error("could not close CNN reference");
        std::cout << "LibTorch " << TORCH_VERSION << " | CNN loss " << loss.item<float>() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
