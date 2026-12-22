-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local nn = sm.nn

local width, intermediate, heads, kv_heads, depth, vocabulary = 576, 1536, 9, 3, 30, 49152
local head_width, epsilon = width / heads, 1e-5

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
    return round(input:matmul(weight:transpose(1, 2)), self.output_dtype)
end

local function normalize(self, input)
    if input:dtype() == "float32" then return nn.rms_norm(input, { epsilon = epsilon, weight = self.weight }) end
    -- Llama rounds the normalized activation before multiplying by the learned weight.
    local normalized = nn.rms_norm(input, { epsilon = epsilon }):cast("float32")
    return (normalized * self.weight:cast("float32")):cast("bfloat16")
end

local function embed(self, ids)
    local count = ids:numel()
    local index = ids:reshape({ count, 1 }):expand({ count, width })
    local batch, time = unpack(ids:shape())
    return sm.gather(self.weight, 1, index):reshape({ batch, time, width })
end

local function add(left, right)
    local dtype = left:dtype()
    return round(round(left, "float32") + round(right, "float32"), dtype)
end

local function block(self, input, rotary, observe, prefix, cache)
    local batch, time = unpack(input:shape())
    local norm = self.input_layernorm(input)
    local attn = self.self_attn
    local function split(project, count)
        return project(norm):reshape({ batch, time, count, head_width }):transpose(2, 3)
    end
    local q = nn.rope(split(attn.q_proj, heads), rotary)
    local k = nn.rope(split(attn.k_proj, kv_heads), rotary)
    local v = split(attn.v_proj, kv_heads)
    local attention = nn.scaled_dot_product_attention(q, k, v, { causal = true, cache = cache })
    local projected = attn.o_proj(attention:transpose(2, 3):to(input:device()):reshape({ batch, time, width }))
    local residual = add(input, projected)
    local post_norm = self.post_attention_layernorm(residual)
    local mlp = self.mlp
    local gate, up = nn.silu(mlp.gate_proj(post_norm)), mlp.up_proj(post_norm)
    local activated = round(round(gate, "float32") * round(up, "float32"), up:dtype())
    local output = add(residual, mlp.down_proj(activated))
    if observe then
        observe(prefix .. "query", q)
        observe(prefix .. "attention", projected)
        observe(prefix .. "gate", activated)
        return observe(prefix .. "residual", output) or output
    end
    return output
end

local function forward(self, ids, observe, observe_embedding, caches, offset)
    offset = offset or 0
    local time, context = ids:shape()[2], self.rotary:shape()[1]
    assert(time and time > 0 and offset + time <= context, "SmolLM2 input exceeds its rotary context")
    local rotary = { tables = self.rotary:slice(1, offset + 1, offset + time) }
    local hidden = self.model.embed_tokens(ids)
    if observe then observe("embedding", hidden) end
    if observe_embedding then hidden = observe_embedding(hidden) end
    for i = 0, depth - 1 do
        hidden = self.model.layers[tostring(i)](hidden, rotary, observe, i .. "/", caches and caches[i + 1])
    end
    local normalized = self.model.norm(hidden):reshape({ ids:numel(), width })
    local logits = self.lm_head(normalized)
    if observe then
        observe("normalized", normalized)
        observe("logits", logits)
    end
    return logits, normalized
end

local function new_cache(self, batch, capacity)
    local context = self.rotary:shape()[1]
    capacity = capacity or context
    assert(capacity <= context, "SmolLM2 cache capacity exceeds its rotary context")
    local caches = {}
    for i = 1, depth do
        caches[i] = nn.KVCache({ batch = batch, heads = kv_heads, key_depth = head_width, capacity = capacity,
            device = self.lm_head.weight:device(), dtype = self.lm_head.weight:dtype() })
    end
    return caches
end

local function decode(self, ids, caches)
    assert(type(caches) == "table" and #caches == depth, "SmolLM2 expects one cache per layer")
    local offset = caches[1]:length()
    local seen = {}
    for i = 1, depth do
        local cache = caches[i]
        assert(cache and not seen[cache], "SmolLM2 requires a distinct cache for each layer")
        assert(cache:length() == offset, "SmolLM2 cache lengths differ across layers")
        seen[cache] = true
    end
    local ok, logits, normalized = pcall(sm.no_grad, forward, self, ids, nil, nil, caches, offset)
    if not ok then
        for _, cache in ipairs(caches) do cache:truncate(offset) end
        error(logits, 0)
    end
    return logits, normalized
end

local function build(time, device, use_bf16, train, read, names, quantization)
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
    local function norm(name)
        local weight = take(name, { width })
        if use_bf16 and not train then return explicit_precision(normalize, weight) end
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
            :register_module("q_proj", project(path .. "self_attn.q_proj", width, width))
            :register_module("k_proj", project(path .. "self_attn.k_proj", width, kv_heads * head_width))
            :register_module("v_proj", project(path .. "self_attn.v_proj", width, kv_heads * head_width))
            :register_module("o_proj", project(path .. "self_attn.o_proj", width, width))
        local mlp = nn.Module(function() end)
            :register_module("gate_proj", project(path .. "mlp.gate_proj", width, intermediate))
            :register_module("up_proj", project(path .. "mlp.up_proj", width, intermediate))
            :register_module("down_proj", project(path .. "mlp.down_proj", intermediate, width))
        layers:register_module(tostring(i), nn.Module(block):register_module("self_attn", attn):register_module("mlp", mlp)
            :register_module("input_layernorm", norm(path .. "input_layernorm"))
            :register_module("post_attention_layernorm", norm(path .. "post_attention_layernorm")))
        if i % 5 == 4 then collectgarbage("collect") end
    end
    backbone:register_module("norm", norm("model.norm"))
    for _, name in ipairs(names or {}) do assert(used[name], "unexpected SmolLM2 checkpoint tensor " .. name) end
    local rotary = nn.rope_tables(time, { dims = head_width, base = 100000, device = device })
    local head = use_bf16 and explicit_precision(linear, embedding.weight)
        or nn.Linear(width, vocabulary, { weight = embedding.weight, bias = false })
    local model = nn.Module(forward):register_module("model", backbone):register_module("lm_head", head)
        :register_buffer("rotary", rotary, { persistent = false })
    model.new_cache, model.decode = new_cache, decode
    return model
end

return function(path, time, device, use_bf16, train, quantization)
    assert(not quantization or (path and not use_bf16 and not train),
        "SmolLM2 quantization requires an inference checkpoint and FP32 activations")
    if path == nil then
        assert(not use_bf16, "SmolLM2 initialization uses FP32 parameters")
        return build(time, device, false, train)
    end
    return sm.checkpoint.with_tensors(path, function(read, names)
        return build(time, device, use_bf16, train, read, names, quantization)
    end)
end
