// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using at::Tensor;
constexpr int heads = 32, kv_heads = 8, head_width = 128, vocabulary = 32768, layers = 32;
constexpr int width = heads * head_width;
constexpr double rope_base = 1000000.0, epsilon = 1e-5;
const at::Device gpu(at::kCUDA, 0);

struct Layer {
    Tensor pre, post, q, k, v, out, gate, up, down;
};

struct Cache {
    Tensor key, value;
};

struct RequestCache {
    std::array<Cache, layers> layer;
    int64_t length = 0;
    int64_t capacity = 0;
};
using Weights = std::unordered_map<std::string, Tensor>;

Weights read_weights(const std::filesystem::path& manifest, const std::filesystem::path& checkpoint) {
    std::ifstream index(manifest);
    TORCH_CHECK(index, "cannot open weight manifest");
    Weights weights;
    std::unordered_map<std::string, std::ifstream> shards;
    std::string name, shard;
    int64_t offset, bytes, rank;
    while (index >> name >> shard >> offset >> bytes >> rank) {
        TORCH_CHECK(std::filesystem::path(shard).filename() == shard && offset > 0 && bytes > 0
            && (rank == 1 || rank == 2), "invalid weight record for ", name);
        std::vector<int64_t> shape(rank);
        for (auto& dim : shape) {
            TORCH_CHECK((index >> dim) && dim > 0, "invalid dimension for ", name);
        }
        auto host = at::empty(shape, at::kBFloat16);
        TORCH_CHECK(host.nbytes() == static_cast<std::size_t>(bytes), "size mismatch for ", name);
        auto [it, inserted] = shards.try_emplace(shard);
        auto& file = it->second;
        if (inserted) file.open(checkpoint / shard, std::ios::binary);
        TORCH_CHECK(file, "cannot open shard ", shard);
        file.seekg(offset);
        file.read(reinterpret_cast<char*>(host.data_ptr()), bytes);
        TORCH_CHECK(file && weights.emplace(name, host.to(gpu)).second, "cannot read ", name);
    }
    TORCH_CHECK(index.eof() && weights.size() == 3 + layers * 9, "incomplete Mistral weight manifest");
    return weights;
}

Tensor norm(const Tensor& value, const Tensor& weight) {
    const auto fp32 = value.to(at::kFloat);
    return (fp32 * (fp32.square().mean(-1, true) + epsilon).rsqrt()).to(value.scalar_type()) * weight;
}

Tensor rotate(const Tensor& value, const Tensor& cosine, const Tensor& sine) {
    const auto halves = value.chunk(2, -1);
    return value * cosine + at::cat({-halves[1], halves[0]}, -1) * sine;
}

class Model {
public:
    Model(const Weights& weights, int context) {
        embedding = weights.at("model.embed_tokens.weight");
        final_norm = weights.at("model.norm.weight");
        head = weights.at("lm_head.weight");
        for (int i = 0; i < layers; ++i) {
            const auto prefix = "model.layers." + std::to_string(i) + ".";
            const auto weight = [&](const char* name) { return weights.at(prefix + name + ".weight"); };
            block[i] = {weight("input_layernorm"), weight("post_attention_layernorm"),
                weight("self_attn.q_proj"), weight("self_attn.k_proj"), weight("self_attn.v_proj"),
                weight("self_attn.o_proj"), weight("mlp.gate_proj"), weight("mlp.up_proj"),
                weight("mlp.down_proj")};
        }
        const auto fp32 = at::TensorOptions().device(gpu).dtype(at::kFloat);
        const auto inverse = at::pow(rope_base, at::arange(0, head_width, 2, fp32) / head_width).reciprocal();
        const auto phase = at::arange(context, fp32).unsqueeze(1) * inverse.unsqueeze(0);
        const auto angles = at::cat({phase, phase}, -1);
        cosine = angles.cos().to(at::kBFloat16);
        sine = angles.sin().to(at::kBFloat16);
    }

    Tensor forward(const Tensor& ids, RequestCache& cache) const {
        const auto length = ids.size(1);
        const auto past = cache.length;
        TORCH_CHECK(past == 0 || length == 1, "cached decode expects one query token");
        const auto cos = cosine.narrow(0, past, length), sin = sine.narrow(0, past, length);
        auto hidden = at::embedding(embedding, ids);
        for (int i = 0; i < layers; ++i) {
            const auto& layer = block[i];
            const auto pre = norm(hidden, layer.pre);
            const auto project = [&](const Tensor& matrix, int count) {
                return at::linear(pre, matrix).view({1, length, count, head_width}).transpose(1, 2);
            };
            const auto query = rotate(project(layer.q, heads), cos, sin);
            auto key = rotate(project(layer.k, kv_heads), cos, sin);
            auto value = project(layer.v, kv_heads);
            auto& current = cache.layer[i];
            if (cache.capacity > 0) {
                if (past == 0) {
                    current.key = at::empty({1, kv_heads, cache.capacity, head_width}, key.options());
                    current.value = at::empty_like(current.key);
                }
                current.key.narrow(2, past, length).copy_(key);
                current.value.narrow(2, past, length).copy_(value);
                key = current.key.narrow(2, 0, past + length);
                value = current.value.narrow(2, 0, past + length);
            } else {
                if (past > 0) {
                    key = at::cat({current.key, key}, 2);
                    value = at::cat({current.value, value}, 2);
                }
                current = {key, value};
            }
            const auto attention = at::scaled_dot_product_attention(
                query, key, value, std::nullopt, 0.0, past == 0 && length > 1, std::nullopt, true);
            auto residual = hidden + at::linear(attention.transpose(1, 2).reshape({1, length, width}), layer.out);
            const auto post = norm(residual, layer.post);
            const auto gated = at::silu(at::linear(post, layer.gate)) * at::linear(post, layer.up);
            hidden = residual + at::linear(gated, layer.down);
        }
        cache.length += length;
        return at::linear(norm(hidden.narrow(1, length - 1, 1), final_norm), head);
    }

private:
    std::array<Layer, layers> block;
    Tensor embedding, final_norm, head, cosine, sine;
};

using Clock = std::chrono::steady_clock;
double ms(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

using DeviceStats = decltype(c10::cuda::CUDACachingAllocator::getDeviceStats(0));

void write_pool(const DeviceStats& memory) {
    std::cout << "{\"allocated_bytes\":" << memory.allocated_bytes[0].current
        << ",\"reserved_bytes\":" << memory.reserved_bytes[0].current
        << ",\"peak_allocated_bytes\":" << memory.allocated_bytes[0].peak
        << ",\"peak_reserved_bytes\":" << memory.reserved_bytes[0].peak << "}";
}

double request(const Model& model, const Tensor& prompt, int generated, int trial, bool preallocated,
               bool phase_peaks = false, std::ostream* trace = nullptr, const std::vector<Tensor>* inputs = nullptr) {
    RequestCache cache;
    if (preallocated) cache.capacity = prompt.size(1) + generated;
    c10::cuda::device_synchronize();
    c10::cuda::CUDACachingAllocator::resetPeakStats(0);
    std::optional<DeviceStats> initial;
    if (phase_peaks) initial = c10::cuda::CUDACachingAllocator::getDeviceStats(0);
    const auto start = Clock::now();
    auto token = model.forward(prompt, cache).argmax(-1);
    const auto first = token.item<int64_t>();
    const auto first_at = Clock::now();
    std::optional<DeviceStats> prefill;
    if (phase_peaks) {
        prefill = c10::cuda::CUDACachingAllocator::getDeviceStats(0);
        c10::cuda::CUDACachingAllocator::resetPeakStats(0);
    }
    if (trace) *trace << "[" << first;
    for (int i = 1; i < generated; ++i) {
        token = model.forward(inputs ? (*inputs)[i - 1] : token, cache).argmax(-1);
        if (trace) *trace << "," << token.item<int64_t>();
    }
    const auto last = token.item<int64_t>();
    const auto finished = Clock::now();
    if (trace) *trace << "]\n";
    const auto total_ms = ms(finished - start);
    if (trial == 0) return total_ms;
    const auto memory = c10::cuda::CUDACachingAllocator::getDeviceStats(0);
    std::cout << std::setprecision(10)
        << "{\"runtime\":\"LibTorch\",\"precision\":\"bfloat16\",\"context\":" << prompt.size(1)
        << ",\"cache\":\"" << (preallocated ? "preallocated" : "dynamic") << "\""
        << ",\"generated\":" << generated << ",\"trial\":" << trial
        << ",\"first_token\":" << first << ",\"last_token\":" << last
        << ",\"ttft_ms\":" << ms(first_at - start) << ",\"decode_ms\":" << ms(finished - first_at)
        << ",\"total_ms\":" << total_ms
        << ",\"peak_allocated_bytes\":" << std::max(memory.allocated_bytes[0].peak,
            prefill ? prefill->allocated_bytes[0].peak : 0)
        << ",\"peak_reserved_bytes\":" << std::max(memory.reserved_bytes[0].peak,
            prefill ? prefill->reserved_bytes[0].peak : 0);
    if (prefill) {
        std::cout << ",\"start_pool\":";
        write_pool(*initial);
        std::cout << ",\"prefill_pool\":";
        write_pool(*prefill);
        std::cout << ",\"decode_pool\":";
        write_pool(memory);
    }
    if (inputs) std::cout << ",\"decode_input\":\"fixed-v1\"";
    std::cout << "}" << std::endl;
    return total_ms;
}

void probe(const Model& model, const Tensor& prompt, const char* path, bool preallocated) {
    RequestCache cache;
    if (preallocated) cache.capacity = prompt.size(1);
    const auto host = model.forward(prompt, cache).to(at::kCPU, at::kFloat).contiguous();
    const auto* logits = host.const_data_ptr<float>();
    std::ofstream file(path);
    file << std::setprecision(9) << "[";
    for (int64_t i = 0; i < host.numel(); ++i) file << (i == 0 ? "" : ",") << logits[i];
    file << "]\n";
    TORCH_CHECK(file, "cannot write probe logits");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        TORCH_CHECK(argc == 6 || argc == 7,
            "usage: libtorch-reference MANIFEST CHECKPOINT CONTEXT GENERATED TRIALS [PROBE.json]");
        const int length = std::stoi(argv[3]), generated = std::stoi(argv[4]), trials = std::stoi(argv[5]);
        TORCH_CHECK(length >= 512 && length <= 32768 && generated >= 2 && generated <= 32768 - length
            && trials > 0, "invalid context, output length, or trial count");
        c10::InferenceMode inference;
        const auto* cache_mode = std::getenv("LIBTORCH_STATIC_CACHE");
        const bool preallocated = cache_mode && std::string(cache_mode) == "1";
        const auto* duration = std::getenv("SMOLLM_SUSTAINED_MS");
        const auto sustained_ms = duration ? std::stoll(duration) : 0;
        TORCH_CHECK(sustained_ms >= 0, "sustained duration must be nonnegative");
        at::globalContext().setAllowTF32CuBLAS(false);
        const auto load_start = Clock::now();
        const Model model(read_weights(argv[1], argv[2]), length + generated);
        if (sustained_ms > 0) {
            c10::cuda::device_synchronize();
            std::cout << "{\"runtime\":\"LibTorch\",\"stage\":\"load\",\"elapsed_ms\":"
                << ms(Clock::now() - load_start) << ",\"pool\":";
            write_pool(c10::cuda::CUDACachingAllocator::getDeviceStats(0));
            std::cout << "}" << std::endl;
        }
        const auto ids = (at::arange(1, length + 1, at::TensorOptions().device(gpu).dtype(at::kLong)) * 503)
            .remainder(vocabulary).unsqueeze(0);
        const auto warmup = ids.narrow(1, 0, 512);
        std::vector<Tensor> inputs;
        if (const auto* fixed = std::getenv("SMOLLM_FIXED_DECODE"); fixed && std::string(fixed) == "1") {
            const auto sequence = (at::arange(length + 1, length + generated, ids.options()) * 503)
                .remainder(vocabulary).unsqueeze(0);
            for (int i = 0; i < generated - 1; ++i) inputs.push_back(sequence.narrow(1, i, 1));
        }
        const auto* fixed_inputs = inputs.empty() ? nullptr : &inputs;
        if (argc == 7) probe(model, warmup, argv[6], preallocated);
        request(model, warmup, 16, 0, preallocated, false, nullptr, generated >= 16 ? fixed_inputs : nullptr);
        double measured_ms = 0;
        for (int trial = 1; trial <= trials || measured_ms < sustained_ms; ++trial)
            measured_ms += request(model, ids, generated, trial, preallocated, sustained_ms > 0, nullptr, fixed_inputs);
        if (const auto* path = std::getenv("SMOLLM_TOKEN_TRACE"); path && *path) {
            std::ofstream trace(path);
            TORCH_CHECK(trace, "cannot open token trace");
            request(model, ids, generated, 0, preallocated, false, &trace, fixed_inputs);
            trace.close();
            TORCH_CHECK(trace, "cannot write token trace");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
