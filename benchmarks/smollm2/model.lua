-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local cached_attention = require("snowmoon.nn.scaled_dot_product_attention").cached
local tensor = require("snowmoon.core.tensor")
local kv_cache = require("snowmoon.nn.kv_cache")
local rms_norm = require("snowmoon.nn.rms_norm")
local bf16_pairwise = require("benchmarks.inference.kernels.bf16_pairwise")
local bf16_packed_gate = require("benchmarks.inference.kernels.bf16_packed_gate")
local bf16_projection = require("benchmarks.inference.kernels.bf16_projection")
local nn = sm.nn

local architectures = {
    ["135m"] = { width = 576, intermediate = 1536, heads = 9, kv_heads = 3, depth = 30, rope_base = 100000, vocabulary = 49152, epsilon = 1e-5 },
    ["1.7b"] = { width = 2048, intermediate = 8192, heads = 32, kv_heads = 32, depth = 24, rope_base = 130000, vocabulary = 49152, epsilon = 1e-5 },
    ["3b"] = { width = 2048, intermediate = 11008, heads = 16, kv_heads = 4, depth = 36,
        rope_base = 5000000, rope_interval = 4, vocabulary = 128256, epsilon = 1e-6 },
    ["mistral7b"] = { width = 4096, intermediate = 14336, heads = 32, kv_heads = 8, depth = 32,
        rope_base = 1000000, vocabulary = 32768, epsilon = 1e-5, untied_embeddings = true },
}

local function round(value, dtype)
    return value:dtype() == dtype and value or value:cast(dtype)
end

local function linear(self, input)
    local weight = self.weight
    local dtype = self.compute_dtype
    input = round(input, dtype)
    weight = round(weight, dtype)
    if dtype == "bfloat16" and input:device() == "cpu" then
        -- Widen already-rounded operands exactly so the CPU can use its FP32 BLAS.
        input, weight = input:cast("float32"), weight:cast("float32")
    end
    weight = weight:transpose(1, 2)
    return (self.output_dtype == "bfloat16" and bf16_projection(input, weight))
        or round(input:matmul(weight), self.output_dtype)
end

local function normalize(self, input)
    local epsilon = self.epsilon
    if input:dtype() == "float32" then return nn.rms_norm(input, { epsilon = epsilon, weight = self.weight }) end
    local fused = rms_norm.bf16_round_weight(input, self.weight, epsilon)
    if fused then return fused end
    -- Llama rounds the normalized activation before multiplying by the learned weight.
    local normalized = nn.rms_norm(input, { epsilon = epsilon })
    return bf16_pairwise(normalized, self.weight, true)
        or (normalized:cast("float32") * self.weight:cast("float32")):cast("bfloat16")
end

local function embed(self, ids)
    local width = self.weight:shape()[2]
    local count = ids:numel()
    local index = ids:contiguous():reshape({ count, 1 }):expand({ count, width })
    local batch, time = unpack(ids:shape())
    return sm.gather(self.weight, 1, index):reshape({ batch, time, width })
end

local function add(left, right)
    local dtype = left:dtype()
    return bf16_pairwise(left, right, false)
        or round(round(left, "float32") + round(right, "float32"), dtype)
end

local function block(self, input, rotary, observe, prefix, cache, cache_only)
    local batch, time, width = unpack(input:shape())
    local architecture = self.architecture
    local heads, kv_heads = architecture.heads, architecture.kv_heads
    local head_width = width / heads
    local norm = self.input_layernorm(input)
    local attn = self.self_attn
    local function split(projected, count)
        if cache and attn.qkv_proj and time > 1 and projected:device() == "cuda" then
            -- Split the last axis in place. RoPE and cache writes accept the packed row stride.
            local source = tensor.state(projected)
            local strides = source.strides
            return tensor.alias(source, { batch, count, time, head_width },
                { strides[1], head_width * strides[3], strides[2], strides[3] }, source.offset, source.count)
        end
        return projected:contiguous():reshape({ batch, time, count, head_width }):transpose(2, 3)
    end
    local q, k, v
    if attn.qkv_proj then
        local qkv, kv_width = attn.qkv_proj(norm), kv_heads * head_width
        if not cache_only then q = qkv:slice(3, 1, width) end
        k = qkv:slice(3, width + 1, width + kv_width)
        v = qkv:slice(3, width + kv_width + 1, width + 2 * kv_width)
    else
        if not cache_only then q = attn.q_proj(norm) end
        k = attn.k_proj(norm)
    end
    if q then q = split(q, heads) end
    k = split(k, kv_heads)
    if self.use_rope then
        if q then q = nn.rope(q, rotary) end
        k = nn.rope(k, rotary)
    end
    v = split(v or attn.v_proj(norm), kv_heads)
    if cache_only then return kv_cache.with_append(cache, k, v, function() end) end
    local attention
    if cache and time > 1 and attn.o_proj.output_dtype == "bfloat16" and q:device() == "cuda" then
        attention = cached_attention(q, k, v, cache, nil, true)
    else
        attention = nn.scaled_dot_product_attention(q, k, v, { causal = true, cache = cache })
    end
    local attention_rows = attention:transpose(2, 3)
    if attn.o_proj.output_dtype == "bfloat16" and attention_rows:device() == "cuda" then
        attention_rows = round(attention_rows, "bfloat16")
    end
    local projected = attn.o_proj(attention_rows:contiguous():reshape({ batch, time, width }))
    local residual = add(input, projected)
    local post_norm = self.post_attention_layernorm(residual)
    local mlp = self.mlp
    local gate, up, activated
    if mlp.gate_up_proj then
        local gate_up, intermediate = mlp.gate_up_proj(post_norm), architecture.intermediate
        activated = bf16_packed_gate(gate_up)
        if not activated then
            gate = nn.silu(gate_up:slice(3, 1, intermediate))
            up = gate_up:slice(3, intermediate + 1, intermediate * 2)
        end
    else
        gate, up = nn.silu(mlp.gate_proj(post_norm)), mlp.up_proj(post_norm)
    end
    activated = activated or bf16_pairwise(gate, up, true)
        or round(round(gate, "float32") * round(up, "float32"), up:dtype())
    local output = add(residual, mlp.down_proj(activated))
    if observe then
        observe(prefix .. "query", q)
        observe(prefix .. "attention", projected)
        observe(prefix .. "gate", activated)
        return observe(prefix .. "residual", output) or output
    end
    return output
end

local function forward(self, ids, observe, observe_embedding, caches, offset, last_only, cache_only)
    offset = offset or 0
    local time, context = ids:shape()[2], self.rotary:shape()[1]
    assert(time and time > 0 and offset + time <= context, "SmolLM2 input exceeds its rotary context")
    local rotary = { tables = self.rotary:slice(1, offset + 1, offset + time) }
    local hidden = self.model.embed_tokens(ids)
    if observe then observe("embedding", hidden) end
    if observe_embedding then hidden = observe_embedding(hidden) end
    local architecture = self.architecture
    for i = 0, architecture.depth - 1 do
        -- Earlier prefill chunks only need to populate the final layer's KV cache.
        hidden = self.model.layers[tostring(i)](hidden, rotary, observe, i .. "/", caches and caches[i + 1],
            cache_only and i == architecture.depth - 1)
    end
    if cache_only then return end
    if last_only then hidden = hidden:slice(2, time, time) end
    local rows = last_only and ids:shape()[1] or ids:numel()
    local normalized = self.model.norm(hidden):reshape({ rows, architecture.width })
    local logits = self.lm_head(normalized)
    if observe then
        observe("normalized", normalized)
        observe("logits", logits)
    end
    return logits, normalized
end

local function new_cache(self, batch, capacity, preallocate)
    local context = self.rotary:shape()[1]
    capacity = capacity or context
    assert(capacity <= context, "SmolLM2 cache capacity exceeds its rotary context")
    local architecture = self.architecture
    local caches = {}
    for i = 1, architecture.depth do
        caches[i] = nn.KVCache({ batch = batch, heads = architecture.kv_heads,
            key_depth = architecture.width / architecture.heads, capacity = capacity, preallocate = preallocate,
            device = self.lm_head.weight:device(), dtype = self.lm_head.weight:dtype() })
    end
    return caches
end

local function cache_offset(self, caches)
    local depth = self.architecture.depth
    assert(type(caches) == "table" and #caches == depth, "SmolLM2 expects one cache per layer")
    local offset = caches[1]:length()
    local seen = {}
    for i = 1, depth do
        local cache = caches[i]
        assert(cache and not seen[cache], "SmolLM2 requires a distinct cache for each layer")
        assert(cache:length() == offset, "SmolLM2 cache lengths differ across layers")
        seen[cache] = true
    end
    return offset
end

local function decode(self, ids, caches, last_only, cache_only)
    local offset = cache_offset(self, caches)
    local ok, logits, normalized = pcall(sm.no_grad, forward, self, ids, nil, nil, caches, offset, last_only, cache_only)
    if not ok then
        for _, cache in ipairs(caches) do cache:truncate(offset) end
        error(logits, 0)
    end
    return logits, normalized
end

local function decode_last(self, ids, caches)
    return decode(self, ids, caches, true)
end

local function prefill(self, ids, caches, chunk_size)
    assert(type(chunk_size) == "number" and chunk_size >= 1 and chunk_size % 1 == 0,
        "prefill chunk size must be a positive integer")
    local time = ids:shape()[2]
    assert(time and time > 0, "prefill requires a nonempty prompt")
    local offset = cache_offset(self, caches)
    assert(offset + time <= self.rotary:shape()[1], "prefill exceeds the rotary context")
    local function run()
        for start = 1, time, chunk_size do
            local stop = math.min(start + chunk_size - 1, time)
            local logits, normalized = decode(self, ids:slice(2, start, stop), caches, true, stop < time)
            if stop == time then return logits, normalized end
        end
    end
    local ok, logits, normalized = pcall(run)
    if not ok then
        for _, cache in ipairs(caches) do cache:truncate(offset) end
        error(logits, 0)
    end
    return logits, normalized
end

local function build(time, device, use_bf16, train, architecture, read, names, quantization, pack_projections)
    local width, intermediate, kv_heads, depth =
        architecture.width, architecture.intermediate, architecture.kv_heads, architecture.depth
    local head_width = width / architecture.heads
    local vocabulary, epsilon = architecture.vocabulary, architecture.epsilon
    local compute_dtype = use_bf16 and "bfloat16" or "float32"
    local parameter_dtype = train and "float32" or compute_dtype
    local used = {}
    local function take(name, shape, target)
        if not read then return nil end
        name = name .. ".weight"
        local weight = read(name, { shape = shape, source_dtype = "bfloat16", dtype = parameter_dtype, device = target or device })
        used[name] = true
        if train then weight:requires_grad_() end
        return weight
    end
    local function explicit_precision(forward, weight)
        local module = nn.Module(forward):register_parameter("weight", weight)
        module.compute_dtype, module.output_dtype = compute_dtype, parameter_dtype
        return module
    end
    local function project(name, input, output)
        if quantization then
            local weight = take(name, { output, input }, "cpu")
            return nn.quantize_linear(weight, { bits = quantization.bits, group_size = quantization.group_size,
                device = device })
        end
        local weight = take(name, { output, input })
        if use_bf16 then return explicit_precision(linear, weight) end
        return nn.Linear(input, output, { weight = weight, device = device, bias = false })
    end
    local function grouped_project(path, names, sizes)
        local rows = 0
        for _, size in ipairs(sizes) do rows = rows + size end
        local weight
        if device == "cuda" then
            -- Each slice is contiguous, so copy the CPU weights into final storage directly.
            weight = tensor.empty({ rows, width }, device, parameter_dtype)
            local offset = 0
            for i, name in ipairs(names) do
                local size = sizes[i]
                weight:slice(1, offset + 1, offset + size):copy_(take(path .. name, { size, width }, "cpu"))
                offset = offset + size
            end
        else
            local weights = {}
            for i, name in ipairs(names) do weights[i] = take(path .. name, { sizes[i], width }) end
            weight = sm.concat(weights, 1)
        end
        if use_bf16 then return explicit_precision(linear, weight) end
        return nn.Linear(width, rows, { weight = weight, device = device, bias = false })
    end
    local function norm(name)
        local weight = take(name, { width })
        if use_bf16 and not train then
            local module = explicit_precision(normalize, weight)
            module.epsilon = epsilon
            return module
        end
        return nn.RMSNorm(width, { weight = weight, device = device, epsilon = epsilon })
    end

    local weight = take("model.embed_tokens", { vocabulary, width })
    local embedding
    if parameter_dtype == "bfloat16" then
        embedding = explicit_precision(embed, weight)
    else
        embedding = nn.Embedding(vocabulary, width, { weight = weight, device = device })
    end
    local layers = nn.Module(function() end)
    local backbone = nn.Module(function() end):register_module("embed_tokens", embedding):register_module("layers", layers)
    for i = 0, depth - 1 do
        local path = "model.layers." .. i .. "."
        local attn = nn.Module(function() end)
        local mlp = nn.Module(function() end)
        local kv_width = kv_heads * head_width
        if pack_projections then
            attn:register_module("qkv_proj", grouped_project(path .. "self_attn.",
                { "q_proj", "k_proj", "v_proj" }, { width, kv_width, kv_width }))
            mlp:register_module("gate_up_proj", grouped_project(path .. "mlp.",
                { "gate_proj", "up_proj" }, { intermediate, intermediate }))
        else
            attn:register_module("q_proj", project(path .. "self_attn.q_proj", width, width))
                :register_module("k_proj", project(path .. "self_attn.k_proj", width, kv_width))
                :register_module("v_proj", project(path .. "self_attn.v_proj", width, kv_width))
            mlp:register_module("gate_proj", project(path .. "mlp.gate_proj", width, intermediate))
                :register_module("up_proj", project(path .. "mlp.up_proj", width, intermediate))
        end
        attn:register_module("o_proj", project(path .. "self_attn.o_proj", width, width))
        mlp:register_module("down_proj", project(path .. "mlp.down_proj", intermediate, width))
        local layer = nn.Module(block):register_module("self_attn", attn):register_module("mlp", mlp)
            :register_module("input_layernorm", norm(path .. "input_layernorm"))
            :register_module("post_attention_layernorm", norm(path .. "post_attention_layernorm"))
        layer.architecture = architecture
        layer.use_rope = not architecture.rope_interval or (i + 1) % architecture.rope_interval ~= 0
        layers:register_module(tostring(i), layer)
        if i % 5 == 4 then collectgarbage("collect") end
    end
    backbone:register_module("norm", norm("model.norm"))
    local head_weight = architecture.untied_embeddings and take("lm_head", { vocabulary, width }) or embedding.weight
    for _, name in ipairs(names or {}) do assert(used[name], "unexpected checkpoint tensor " .. name) end
    local rotary = nn.rope_tables(time, { dims = head_width, base = architecture.rope_base, device = device })
    local head = use_bf16 and explicit_precision(linear, head_weight)
        or nn.Linear(width, vocabulary, { weight = head_weight, bias = false })
    local model = nn.Module(forward):register_module("model", backbone):register_module("lm_head", head)
        :register_buffer("rotary", rotary, { persistent = false })
    model.architecture = architecture
    model.new_cache, model.decode, model.decode_last, model.prefill = new_cache, decode, decode_last, prefill
    return model
end

return function(path, time, device, use_bf16, train, quantization, variant, pack_projections)
    local architecture = assert(architectures[variant or "135m"], "unknown SmolLM2 variant")
    assert(not quantization or (path and not use_bf16 and not train),
        "SmolLM2 quantization requires an inference checkpoint and FP32 activations")
    assert(not pack_projections or (path and not train and not quantization),
        "packed projections require an unquantized inference checkpoint")
    if path == nil then
        assert(not use_bf16, "SmolLM2 initialization uses FP32 parameters")
        return build(time, device, false, train, architecture)
    end
    return sm.checkpoint.with_tensors(path, function(read, names)
        return build(time, device, use_bf16, train, architecture, read, names, quantization, pack_projections)
    end, device == "cuda" and pack_projections and { mmap = true } or nil)
end
