// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#include <torch/torch.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using torch::Tensor;
constexpr int width = 128, intermediate = 512, heads = 4, head_width = width / heads;
constexpr int rotary_width = 8, layers = 6, vocabulary = 50304, batch = 2, context = 8;
constexpr double epsilon = 1e-5, learning_rate = 2e-4, weight_decay = 0.1, optimizer_epsilon = 1e-6;

// The reference reads the pinned public fixture directly, independently of the Lua decoder.
class Weights {
public:
    Weights(const fs::path& path, torch::ScalarType precision) : file(path, std::ios::binary), precision(precision) {
        file.seekg(0, std::ios::end);
        const auto length = file.tellg();
        TORCH_CHECK(length >= static_cast<std::streamoff>(sizeof(header_size)), "truncated Pythia file");
        file.seekg(0);
        file.read(reinterpret_cast<char*>(&header_size), sizeof(header_size));
        const auto available = static_cast<std::uint64_t>(length) - sizeof(header_size);
        TORCH_CHECK(file && header_size > 0 && header_size <= 65536 && header_size <= available, "invalid Pythia header");
        data_size = available - header_size;
        std::string header(header_size, '\0');
        file.read(header.data(), header.size());
        TORCH_CHECK(file, "truncated Pythia header");
        metadata = nlohmann::json::parse(header);
    }

    Tensor take(const std::string& name, const std::vector<int64_t>& shape) {
        TORCH_CHECK(!parameters.count(name), "duplicate parameter ", name);
        const auto& info = metadata.at(name);
        const auto& range = info.at("data_offsets");
        Tensor half = torch::empty(shape, torch::kFloat16);
        const auto length = static_cast<std::uint64_t>(half.numel() * half.element_size());
        const auto first = range.at(0).get<std::uint64_t>();
        const auto last = range.at(1).get<std::uint64_t>();
        TORCH_CHECK(info.at("dtype") == "F16" && info.at("shape") == shape
            && last >= first && last <= data_size && last - first == length, "wrong tensor descriptor for ", name);
        file.seekg(sizeof(header_size) + header_size + first);
        file.read(reinterpret_cast<char*>(half.data_ptr<at::Half>()), length);
        TORCH_CHECK(file, "truncated parameter ", name);
        return parameters.emplace(name, half.to(precision).set_requires_grad(true)).first->second;
    }

    std::map<std::string, Tensor> parameters;

private:
    std::ifstream file;
    torch::ScalarType precision;
    std::uint64_t header_size = 0;
    std::uint64_t data_size = 0;
    nlohmann::json metadata;
};

void write_tensor(std::ostream& file, const Tensor& tensor) {
    const auto host = tensor.detach().to(torch::kFloat32).contiguous();
    file.write(reinterpret_cast<const char*>(host.data_ptr<float>()), host.numel() * sizeof(float));
    TORCH_CHECK(file, "failed writing reference trace");
}

struct Affine {
    Tensor weight, bias;
    Affine(Weights& weights, const std::string& path, int in, int out, bool use_bias = true)
        : weight(weights.take(path + ".weight", {out, in})),
          bias(use_bias ? weights.take(path + ".bias", {out}) : Tensor()) {}
    Tensor operator()(const Tensor& input) const { return torch::linear(input, weight, bias); }
};

struct Norm {
    Tensor weight, bias;
    Norm(Weights& weights, const std::string& path) :
        weight(weights.take(path + ".weight", {width})), bias(weights.take(path + ".bias", {width})) {}
    Tensor operator()(const Tensor& input) const { return torch::layer_norm(input, {width}, weight, bias, epsilon); }
};

struct Block {
    Norm attention_norm, mlp_norm;
    Affine qkv, project, expand, contract;
    Block(Weights& weights, const std::string& path) :
        attention_norm(weights, path + ".input_layernorm"), mlp_norm(weights, path + ".post_attention_layernorm"),
        qkv(weights, path + ".attention.query_key_value", width, 3 * width),
        project(weights, path + ".attention.dense", width, width),
        expand(weights, path + ".mlp.dense_h_to_4h", width, intermediate),
        contract(weights, path + ".mlp.dense_4h_to_h", intermediate, width) {}

    Tensor operator()(const Tensor& input, const Tensor& cos, const Tensor& sin, const Tensor& blocked,
                      std::ostream* trace) const {
        auto qkv_heads = qkv(attention_norm(input)).view({batch, context, heads, 3 * head_width}).chunk(3, -1);
        auto rotate = [&](const Tensor& head) {
            auto rotated = head.slice(-1, 0, rotary_width);
            auto halves = rotated.chunk(2, -1);
            auto turned = torch::cat({-halves[1], halves[0]}, -1);
            return torch::cat({rotated * cos + turned * sin, head.slice(-1, rotary_width)}, -1).transpose(1, 2);
        };
        auto query = rotate(qkv_heads[0]);
        auto key = rotate(qkv_heads[1]);
        auto value = qkv_heads[2].transpose(1, 2);
        auto scores = torch::matmul(query, key.transpose(-1, -2)) / std::sqrt(head_width);
        auto probabilities = torch::softmax(scores.masked_fill(blocked, -INFINITY), -1);
        auto joined = torch::matmul(probabilities, value).transpose(1, 2).reshape({batch, context, width});
        auto attention = project(joined);
        auto mlp = contract(torch::gelu(expand(mlp_norm(input)), "none"));
        auto hidden = mlp + attention + input;
        if (trace) {
            write_tensor(*trace, query);
            write_tensor(*trace, attention);
            write_tensor(*trace, mlp);
            write_tensor(*trace, hidden);
        }
        return hidden;
    }
};

Tensor forward(const Tensor& token_ids, const Tensor& embeddings, const std::vector<Block>& blocks,
               const Norm& final_norm, const Affine& output, std::ostream* trace = nullptr) {
    const auto precision = embeddings.scalar_type();
    const auto frequencies = torch::pow(10000.f, -torch::arange(0, rotary_width, 2, precision) / rotary_width);
    const auto positions = torch::arange(context, precision).unsqueeze(1) * frequencies;
    const auto phases = torch::cat({positions, positions}, -1).unsqueeze(1);
    const auto cos = phases.cos(), sin = phases.sin();
    const auto blocked = torch::ones({context, context}, torch::kBool).triu(1);
    auto hidden = torch::embedding(embeddings, token_ids);
    if (trace) write_tensor(*trace, hidden);
    for (const auto& block : blocks) hidden = block(hidden, cos, sin, blocked, trace);
    auto logits = output(final_norm(hidden)).reshape({batch * context, vocabulary});
    if (trace) write_tensor(*trace, logits);
    return logits;
}

int main(int argc, char** argv) {
    TORCH_CHECK(argc == 4 || (argc == 5 && std::string(argv[4]) == "--fp64"),
        "usage: pythia-reference MODEL.safetensors tokens.txt TRACE.bin [--fp64]");
    const bool use_double = argc == 5;
    torch::set_num_threads(1);
    Weights weights(argv[1], use_double ? torch::kFloat64 : torch::kFloat32);
    const auto embeddings = weights.take("gpt_neox.embed_in.weight", {vocabulary, width});
    const Norm final_norm(weights, "gpt_neox.final_layer_norm");
    const Affine output(weights, "embed_out", width, vocabulary, false);
    std::vector<Block> blocks;
    for (int layer = 0; layer < layers; ++layer) {
        blocks.emplace_back(weights, "gpt_neox.layers." + std::to_string(layer));
    }

    std::ifstream fixture(argv[2]);
    std::vector<int64_t> inputs, targets;
    for (int row = 0; row < batch; ++row) {
        int64_t token;
        TORCH_CHECK((fixture >> token) && token >= 0 && token < vocabulary, "invalid token");
        for (int at = 0; at < context; ++at) {
            inputs.push_back(token);
            TORCH_CHECK((fixture >> token) && token >= 0 && token < vocabulary, "invalid token");
            targets.push_back(token);
        }
    }
    std::vector<Tensor> parameters;
    for (const auto& [name, value] : weights.parameters) parameters.push_back(value);
    torch::optim::AdamW optimizer(parameters,
        torch::optim::AdamWOptions(learning_rate).weight_decay(weight_decay).eps(optimizer_epsilon));
    const auto ids = torch::tensor(inputs).reshape({batch, context});
    const auto labels = torch::tensor(targets);
    std::ofstream trace(argv[3], std::ios::binary);
    auto logits = forward(ids, embeddings, blocks, final_norm, output, &trace);
    auto loss = torch::nn::functional::cross_entropy(logits, labels);
    write_tensor(trace, loss);
    loss.backward();
    optimizer.step();
    for (const auto& [name, value] : weights.parameters) {
        const auto& state = static_cast<const torch::optim::AdamWParamState&>(
            *optimizer.state().at(value.unsafeGetTensorImpl()));
        TORCH_CHECK(state.step() == 1, "expected one AdamW update");
        write_tensor(trace, value.grad());
        write_tensor(trace, state.exp_avg());
        write_tensor(trace, state.exp_avg_sq());
        write_tensor(trace, value);
    }
    torch::NoGradGuard guard;
    auto updated_loss = torch::nn::functional::cross_entropy(forward(ids, embeddings, blocks, final_norm, output), labels);
    write_tensor(trace, updated_loss);
    std::cout << "LibTorch Pythia " << (use_double ? "FP64" : "FP32") << " | loss "
        << loss.item<double>() << " -> " << updated_loss.item<double>() << '\n';
}
