// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#include <torch/torch.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

using torch::Tensor;
constexpr int batch = 2, context = 6, width = 576, vocabulary = 49152, sample_count = 257;
struct Architecture {
    int width, heads, kv_heads, layers, vocabulary, rope_interval;
    double rope_base, epsilon;
};
constexpr Architecture small{width, 9, 3, 30, vocabulary, 0, 100000., 1e-5};
constexpr Architecture large{2048, 32, 32, 24, vocabulary, 0, 130000., 1e-5};
constexpr Architecture smollm3{2048, 16, 4, 36, 128256, 4, 5000000., 1e-6};
constexpr double lr = 2e-5, decay = 0.1, adam_eps = 1e-5;
const std::string embedding_name = "model.embed_tokens.weight";

class RoundBFloat16 : public torch::autograd::Function<RoundBFloat16> {
public:
    static Tensor forward(torch::autograd::AutogradContext*, const Tensor& value) {
        return value.to(torch::kBFloat16).to(torch::kFloat32);
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext*,
                                                   torch::autograd::variable_list gradients) {
        return gradients;
    }
};

class Trace {
public:
    Trace(const char* path, const std::string& mode) : file(path, std::ios::binary) {
        file << "smollm2-135m " << mode << '\n';
    }
    void write(const std::string& name, const Tensor& value) {
        const auto host = value.detach().to(torch::kFloat32).contiguous();
        file << name << ' ' << host.numel() << '\n';
        file.write(reinterpret_cast<const char*>(host.data_ptr<float>()), host.numel() * sizeof(float));
        TORCH_CHECK(file, "cannot write SmolLM2 trace");
    }
private:
    std::ofstream file;
};

class Model {
public:
    Model(const char* path, torch::ScalarType type, bool train, Architecture architecture = small)
        : type(type), mixed(train && type == torch::kBFloat16), architecture(architecture) {
        const std::filesystem::path checkpoint(path);
        if (checkpoint.extension() == ".json") {
            std::ifstream index(checkpoint);
            TORCH_CHECK(index, "cannot open Safetensors index");
            const auto manifest = nlohmann::json::parse(index);
            std::set<std::string> shards;
            for (const auto& [name, shard] : manifest.at("weight_map").items()) {
                const auto filename = shard.get<std::string>();
                TORCH_CHECK(std::filesystem::path(filename).filename() == filename, "invalid shard path");
                shards.insert(filename);
            }
            for (const auto& shard : shards) {
                load_weights(checkpoint.parent_path() / shard, train);
            }
            const auto& weight_map = manifest.at("weight_map");
            TORCH_CHECK(weights.size() == weight_map.size(), "Safetensors shard index does not match weights");
            for (const auto& entry : weight_map.items()) {
                TORCH_CHECK(weights.count(entry.key()) == 1, "missing indexed weight ", entry.key());
            }
        } else {
            load_weights(checkpoint, train);
        }
        TORCH_CHECK(weights.size() == static_cast<std::size_t>(2 + 9 * architecture.layers)
            && !weights.count("lm_head.weight"), "unexpected SmolLM state layout");
    }

private:
    void load_weights(const std::filesystem::path& path, bool train) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const auto size = file.tellg();
        std::uint64_t length = 0;
        TORCH_CHECK(size >= static_cast<std::streamoff>(sizeof(length)), "truncated Safetensors file");
        file.seekg(0);
        file.read(reinterpret_cast<char*>(&length), sizeof(length));
        const auto available = static_cast<std::uint64_t>(size) - sizeof(length);
        TORCH_CHECK(length > 0 && length < (1 << 20) && length <= available, "invalid Safetensors header length");
        std::string json(length, '\0');
        file.read(json.data(), json.size());
        TORCH_CHECK(file, "cannot read Safetensors header");
        const auto metadata = nlohmann::json::parse(json);
        for (const auto& [name, info] : metadata.items()) {
            if (name == "__metadata__") continue;
            const auto shape = info.at("shape").get<std::vector<int64_t>>();
            const auto range = info.at("data_offsets").get<std::vector<std::uint64_t>>();
            TORCH_CHECK(info.at("dtype") == "BF16" && range.size() == 2 && range[0] <= range[1]
                && range[1] <= available - length, "invalid tensor descriptor ", name);
            auto packed = torch::empty(shape, torch::kBFloat16);
            TORCH_CHECK(packed.nbytes() == range[1] - range[0], "wrong tensor length ", name);
            file.seekg(sizeof(length) + length + range[0]);
            file.read(reinterpret_cast<char*>(packed.data_ptr<at::BFloat16>()), packed.nbytes());
            TORCH_CHECK(file, "cannot read ", name);
            TORCH_CHECK(weights.emplace(name, packed.to(mixed ? torch::kFloat32 : type).set_requires_grad(train)).second,
                "duplicate tensor ", name);
        }
    }

public:

    Tensor rounded(const Tensor& value) const { return mixed ? value : value.to(type); }

    Tensor linear(const Tensor& input, const Tensor& weight) const {
        if (mixed) {
            // Snowmoon sends FP32 gradients through the operand casts.
            return torch::linear(RoundBFloat16::apply(input), RoundBFloat16::apply(weight));
        }
        if (type != torch::kBFloat16) return torch::linear(input, weight);
        // Accumulate quantized operands in FP32, then round at the projection boundary.
        return rounded(torch::linear(rounded(input).to(torch::kFloat32), rounded(weight).to(torch::kFloat32)));
    }

    Tensor project(const std::string& name, const Tensor& input) const {
        return linear(input, weights.at(name + ".weight"));
    }

    Tensor normalize(const std::string& name, const Tensor& input) const {
        const auto work = type == torch::kBFloat16 ? input.to(torch::kFloat32) : input;
        const auto norm = work * torch::rsqrt(work.square().mean(-1, true) + architecture.epsilon);
        return rounded(norm) * weights.at(name + ".weight");
    }

    Tensor forward(const Tensor& ids, Trace* trace, bool train = false) {
        const auto batch = ids.size(0), context = ids.size(1);
        const auto width = architecture.width, heads = architecture.heads, kv_heads = architecture.kv_heads;
        const auto layers = architecture.layers;
        const auto rope_base = architecture.rope_base;
        const auto head_width = width / heads;
        const auto arithmetic = type == torch::kFloat64 ? type : torch::kFloat32;
        const auto exponent = -torch::arange(0, head_width, 2, arithmetic) / head_width;
        const auto phase = torch::arange(context, arithmetic).unsqueeze(1) * torch::pow(rope_base, exponent);
        const auto angles = torch::cat({phase, phase}, -1);
        const auto cosine = angles.cos(), sine = angles.sin();
        const auto mask = torch::ones({context, context}, torch::kBool).triu(1);
        auto rotate = [&](const Tensor& value) {
            const auto work = value.to(arithmetic);
            const auto half = work.chunk(2, -1);
            return rounded(work * cosine + torch::cat({-half[1], half[0]}, -1) * sine);
        };

        auto hidden = rounded(torch::embedding(weights.at(embedding_name), ids));
        if (train) { embedded = hidden; embedded.retain_grad(); }
        if (trace) trace->write("embedding", hidden);
        for (int layer = 0; layer < layers; ++layer) {
            const auto name = "model.layers." + std::to_string(layer) + ".";
            const auto pre = normalize(name + "input_layernorm", hidden);
            auto split = [&](const char* suffix, int count) {
                return project(name + "self_attn." + suffix, pre).reshape({batch, context, count, head_width}).transpose(1, 2);
            };
            auto query = split("q_proj", heads);
            auto key = split("k_proj", kv_heads);
            if (architecture.rope_interval == 0 || (layer + 1) % architecture.rope_interval != 0) {
                query = rotate(query);
                key = rotate(key);
            }
            key = key.repeat_interleave(heads / kv_heads, 1);
            const auto value = split("v_proj", kv_heads).repeat_interleave(heads / kv_heads, 1);
            const auto scores = torch::matmul(query.to(arithmetic), key.to(arithmetic).transpose(-1, -2)) / std::sqrt(head_width);
            const auto joined = torch::matmul(torch::softmax(scores.masked_fill(mask, -INFINITY), -1), value.to(arithmetic))
                .transpose(1, 2).reshape({batch, context, width});
            const auto attention = project(name + "self_attn.o_proj", joined);
            const auto residual = rounded(hidden + attention);
            const auto post = normalize(name + "post_attention_layernorm", residual);
            const auto gate = rounded(torch::silu(project(name + "mlp.gate_proj", post)));
            const auto gated = rounded(gate * project(name + "mlp.up_proj", post));
            hidden = rounded(residual + project(name + "mlp.down_proj", gated));
            if (trace) {
                const auto prefix = std::to_string(layer) + "/";
                trace->write(prefix + "query", query);
                trace->write(prefix + "attention", attention);
                trace->write(prefix + "gate", gated);
                trace->write(prefix + "residual", hidden);
            }
        }
        const auto final = normalize("model.norm", hidden).reshape({batch * context, width});
        auto logits = linear(final, weights.at(embedding_name));
        if (train) { normalized = final; output = logits; output.retain_grad(); }
        if (trace) { trace->write("normalized", final); trace->write("logits", logits); }
        return logits;
    }

    std::map<std::string, Tensor> weights;
    Tensor embedded, normalized, output;
private:
    torch::ScalarType type;
    bool mixed;
    Architecture architecture;
};

Tensor sample(const Tensor& value) {
    const auto flat = value.detach().contiguous().reshape({-1});
    const auto count = std::min<int64_t>(sample_count, flat.numel());
    auto indices = torch::arange(count, torch::kLong);
    if (count > 1) indices = (indices * (flat.numel() - 1)).floor_divide(count - 1);
    return flat.index_select(0, indices);
}

int main(int argc, char** argv) {
    TORCH_CHECK(argc == 5, "usage: reference MODEL.safetensors tokens.txt TRACE.bin fp32|fp64|bf16|bf16-train|1.7b-last|3b-last");
    const std::string mode(argv[4]);
    if (mode == "1.7b-last" || mode == "3b-last") {
        torch::set_num_threads(4);
        torch::NoGradGuard guard;
        const auto architecture = mode == "3b-last" ? smollm3 : large;
        Model model(argv[1], torch::kFloat32, false, architecture);
        std::ifstream fixture(argv[2]);
        TORCH_CHECK(fixture, "cannot open token fixture");
        const auto prompts = nlohmann::json::parse(fixture).get<std::vector<std::vector<int64_t>>>();
        TORCH_CHECK(!prompts.empty(), "empty token fixture");
        auto result = nlohmann::json::array();
        for (const auto& prompt : prompts) {
            TORCH_CHECK(!prompt.empty() && prompt.size() <= 32
                && std::all_of(prompt.begin(), prompt.end(), [&](auto id) { return id >= 0 && id < architecture.vocabulary; }),
                "invalid prompt");
            const auto ids = torch::tensor(prompt).unsqueeze(0);
            const auto logits = model.forward(ids, nullptr).select(0, ids.size(1) - 1).contiguous();
            const auto* values = logits.data_ptr<float>();
            result.push_back({{"tokens", prompt}, {"logits", std::vector<float>(values, values + logits.numel())}});
        }
        std::ofstream file(argv[3]);
        file << result << '\n';
        TORCH_CHECK(file, "cannot write SmolLM2 reference");
        return 0;
    }
    TORCH_CHECK(mode == "fp32" || mode == "fp64" || mode == "bf16" || mode == "bf16-train", "unknown trace mode");
    const bool train = mode == "fp32" || mode == "bf16-train";
    torch::set_num_threads(2);
    torch::AutoGradMode grad_mode(train);
    Model model(argv[1], mode == "fp32" ? torch::kFloat32 : mode == "fp64" ? torch::kFloat64 : torch::kBFloat16, train);
    std::ifstream fixture(argv[2]);
    std::vector<int64_t> inputs, labels;
    for (int row = 0; row < batch; ++row) {
        int64_t id;
        TORCH_CHECK((fixture >> id) && id >= 0 && id < vocabulary, "invalid input token");
        for (int at = 0; at < context; ++at) {
            inputs.push_back(id);
            TORCH_CHECK((fixture >> id) && id >= 0 && id < vocabulary, "invalid target token");
            labels.push_back(id);
        }
    }
    std::string extra;
    TORCH_CHECK(!(fixture >> extra), "unexpected data in token fixture");
    const auto ids = torch::tensor(inputs).reshape({batch, context}), targets = torch::tensor(labels);
    Trace trace(argv[3], mode);
    const auto logits = model.forward(ids, &trace, train);
    const auto loss = torch::nn::functional::cross_entropy(mode == "bf16" ? logits.to(torch::kFloat32) : logits, targets);
    trace.write("loss.before", loss);
    std::cout << std::setprecision(10) << "LibTorch " << mode << " loss " << loss.item<double>() << '\n';
    if (!train) return 0;

    loss.backward();
    torch::NoGradGuard guard;
    const auto shared = model.weights.at(embedding_name);
    const std::set<int64_t> unique(inputs.begin(), inputs.end());
    std::vector<int64_t> selected(unique.begin(), unique.end());
    selected.push_back(11337);
    const auto rows = torch::tensor(selected);
    const auto input_gradient = model.embedded.grad().reshape({batch * context, width});
    const auto head_input = mode == "bf16-train" ? model.normalized.to(torch::kBFloat16).to(torch::kFloat32) : model.normalized;
    const auto head_rows = torch::matmul(model.output.grad().index_select(1, rows).transpose(0, 1), head_input);
    auto lookup_rows = torch::zeros_like(head_rows);
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto row = std::find(selected.begin(), selected.end(), inputs[i]) - selected.begin();
        lookup_rows[row].add_(input_gradient[i]);
    }
    TORCH_CHECK(torch::allclose(shared.grad().index_select(0, rows), lookup_rows + head_rows, 1e-5, 1e-6),
        "shared gradient does not equal its embedding and projection contributions");
    trace.write("tied.lookup_rows", lookup_rows);
    trace.write("tied.head_rows", head_rows);
    trace.write("tied.gradient", shared.grad());

    std::vector<Tensor> parameters;
    std::map<std::string, Tensor> before;
    for (const auto& [name, value] : model.weights) {
        parameters.push_back(value);
        before.emplace(name, sample(value));
    }
    const auto before_rows = shared.index_select(0, rows);
    torch::optim::AdamW optimizer(parameters, torch::optim::AdamWOptions(lr).weight_decay(decay).eps(adam_eps));
    optimizer.step();
    TORCH_CHECK(optimizer.state().size() == model.weights.size(), "AdamW state must have one entry per parameter");
    for (const auto& [name, value] : model.weights) {
        const auto& state = static_cast<const torch::optim::AdamWParamState&>(
            *optimizer.state().at(value.unsafeGetTensorImpl()));
        TORCH_CHECK(state.step() == 1, "expected one AdamW step for ", name);
        trace.write("gradient/" + name, sample(value.grad()));
        trace.write("first/" + name, sample(state.exp_avg()));
        trace.write("second/" + name, sample(state.exp_avg_sq()));
        trace.write("update/" + name, sample(value) - before.at(name));
        if (name == embedding_name) {
            trace.write("tied.first_rows", state.exp_avg().index_select(0, rows));
            trace.write("tied.second_rows", state.exp_avg_sq().index_select(0, rows));
            trace.write("tied.update_rows", shared.index_select(0, rows) - before_rows);
        }
    }
    const auto after = torch::nn::functional::cross_entropy(model.forward(ids, nullptr), targets);
    trace.write("loss.after", after);
    std::cout << "LibTorch " << mode << " loss after one AdamW update " << after.item<double>() << '\n';
}
