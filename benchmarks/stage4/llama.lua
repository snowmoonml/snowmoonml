-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Stage 4 Llama-style decoder workload: GQA, RoPE, RMSNorm, SwiGLU,
-- training checkpoint/resume, and KV-cache inference parity/timing.
-- Usage: luajit benchmarks/stage4/llama.lua [cpu|cuda]

local sm = require("snowmoon")
local nn = sm.nn
local now = require("benchmarks.clock")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")
local options = { device = device }
local function synchronize()
    if device == "cuda" then sm.cuda.synchronize() end
end
local function median(samples)
    table.sort(samples)
    return samples[math.floor((#samples + 1) / 2)]
end

local vocabulary, width, heads, kv_heads, head_dim = 16, 16, 4, 2, 4
local intermediate, context, depth = 32, 8, 2
local epsilon = 1e-5
local batch, time = 4, 6
local steps, resume_at, rate = 40, 20, 0.05

local function new_model()
    local embed = nn.Embedding(vocabulary, width, { seed = 101, device = device })
    local layers = nn.ModuleList()
    for index = 1, depth do
        local layer = nn.Module(function(self, hidden, rotary, cache)
            local steps_batch, steps_time = unpack(hidden:shape())
            local norm = self.input_norm(hidden)
            local query = self.q_proj(norm):reshape({ steps_batch, steps_time, heads, head_dim }):transpose(2, 3)
            local key = self.k_proj(norm):reshape({ steps_batch, steps_time, kv_heads, head_dim }):transpose(2, 3)
            local value = self.v_proj(norm):reshape({ steps_batch, steps_time, kv_heads, head_dim }):transpose(2, 3)
            query = nn.rope(query, rotary)
            key = nn.rope(key, rotary)
            local attended = nn.scaled_dot_product_attention(query, key, value, { causal = true, cache = cache })
            attended = attended:transpose(2, 3):contiguous():reshape({ steps_batch, steps_time, width })
            hidden = hidden + self.o_proj(attended)
            local post = self.post_norm(hidden)
            local gate = self.gate_proj(post)
            return hidden + self.down_proj(nn.swiglu(gate, self.up_proj(post)))
        end)
        layer:register_module("input_norm", nn.RMSNorm(width, { epsilon = epsilon, device = device }))
        layer:register_module("q_proj", nn.Linear(width, heads * head_dim, { seed = 110 + index, device = device, bias = false }))
        layer:register_module("k_proj", nn.Linear(width, kv_heads * head_dim, { seed = 120 + index, device = device, bias = false }))
        layer:register_module("v_proj", nn.Linear(width, kv_heads * head_dim, { seed = 130 + index, device = device, bias = false }))
        layer:register_module("o_proj", nn.Linear(width, width, { seed = 140 + index, device = device, bias = false }))
        layer:register_module("post_norm", nn.RMSNorm(width, { epsilon = epsilon, device = device }))
        layer:register_module("gate_proj", nn.Linear(width, intermediate, { seed = 150 + index, device = device, bias = false }))
        layer:register_module("up_proj", nn.Linear(width, intermediate, { seed = 160 + index, device = device, bias = false }))
        layer:register_module("down_proj", nn.Linear(intermediate, width, { seed = 170 + index, device = device, bias = false }))
        layers:register_module(tostring(index), layer)
        rawset(layers, index, layer)
    end
    local model = nn.Module(function(self, ids, caches)
        local steps_batch, steps_time = unpack(ids:shape())
        local offset = caches and caches[1]:length() or 0
        assert(offset + steps_time <= context, "Llama input exceeds context")
        local rotary = { tables = self.rotary:slice(1, offset + 1, offset + steps_time) }
        local hidden = self.embed(ids)
        for i = 1, #self.layers do
            hidden = self.layers[i](hidden, rotary, caches and caches[i])
        end
        hidden = self.norm(hidden)
        return self.head(hidden)
    end)
    model:register_module("embed", embed)
    model:register_module("layers", layers)
    model:register_module("norm", nn.RMSNorm(width, { epsilon = epsilon, device = device }))
    model:register_module("head", nn.Linear(width, vocabulary, { weight = embed.weight, device = device, bias = false }))
    local rotary = nn.rope_tables(context, { dims = head_dim, base = 10000, device = device })
    model:register_buffer("rotary", rotary, { persistent = false })
    return model
end

local input_tokens, target_tokens = {}, {}
for sample = 1, batch do
    for step = 1, time do
        input_tokens[#input_tokens + 1] = ((sample * 2 + step) % vocabulary) + 1
        target_tokens[#target_tokens + 1] = ((sample * 2 + step + 1) % vocabulary) + 1
    end
end
local X = sm.indices(input_tokens, { batch, time }, options)
local Y = sm.indices(target_tokens, { batch, time }, options)
local function loss_for(model)
    return nn.cross_entropy(model(X):reshape({ batch * time, vocabulary }), Y:reshape({ batch * time }))
end

local model = new_model()
local optimizer = sm.optim.AdamW(model:parameters(), { lr = rate, weight_decay = 0.01 })
local function train_step()
    optimizer:zero_grad()
    local loss = loss_for(model)
    loss:backward()
    optimizer:step()
    return loss:get()
end
local initial = train_step()
for _ = 2, resume_at do train_step() end
local checkpoint_path = os.tmpname()
os.remove(checkpoint_path)
sm.checkpoint.save(checkpoint_path, { model = model, optimizer = optimizer }, { overwrite = true })
local forward_samples, backward_samples, step_samples = {}, {}, {}
for step = resume_at + 1, steps do
    optimizer:zero_grad()
    synchronize()
    local start = now()
    local loss = loss_for(model)
    synchronize()
    local forward_ms = now() - start
    local backward_start = now()
    loss:backward()
    synchronize()
    local backward_ms = now() - backward_start
    optimizer:step()
    forward_samples[#forward_samples + 1] = forward_ms
    backward_samples[#backward_samples + 1] = backward_ms
    step_samples[#step_samples + 1] = forward_ms + backward_ms
end
local final = sm.no_grad(function() return loss_for(model):get() end)

local restored = new_model()
local restored_optimizer = sm.optim.AdamW(restored:parameters(), { lr = rate, weight_decay = 0.01 })
sm.checkpoint.load(checkpoint_path, { model = restored, optimizer = restored_optimizer })
os.remove(checkpoint_path)
local restored_loss = sm.no_grad(function() return loss_for(restored):get() end)
for _ = resume_at + 1, steps do
    restored_optimizer:zero_grad()
    local loss = loss_for(restored)
    loss:backward()
    restored_optimizer:step()
end
local parameter_error = 0
for index, parameter in ipairs(model:parameters()) do
    local other = restored:parameters()[index]
    parameter_error = math.max(parameter_error, (parameter - other):abs():max():get())
end
local logits_error = sm.no_grad(function()
    return (model(X) - restored(X)):abs():max():get()
end)

local full_logits = sm.no_grad(function() return model(X) end)
local function new_caches()
    local caches = {}
    for index = 1, depth do
        caches[index] = nn.KVCache({ batch = batch, heads = kv_heads, key_depth = head_dim,
            capacity = context, device = device })
    end
    return caches
end
local caches = new_caches()
local cached_error = sm.no_grad(function()
    local first = model(X:slice(2, 1, 3), caches)
    local second = model(X:slice(2, 4, time), caches)
    local combined = sm.concat({ first, second }, 2)
    return (combined - full_logits):abs():max():get()
end)
local decode_error = sm.no_grad(function()
    local next_token = sm.indices({ 1, 2, 3, 4 }, { batch, 1 }, options)
    local cached = model(next_token, caches)
    local full = model(sm.concat({ X, next_token }, 2))
    return (cached - full:slice(2, time + 1, time + 1)):abs():max():get()
end)
local tolerance = device == "cuda" and 5e-5 or 1e-5
local passed = final < initial and parameter_error == 0 and logits_error == 0
    and cached_error <= tolerance and decode_error <= tolerance
print(("STAGE4 llama_result passed=%s config=width:%d,heads:%d,kv_heads:%d,depth:%d,context:%d,vocab:%d steps=%d initial_loss=%.9g final_loss=%.9g checkpoint_parameter_error=%.9g checkpoint_logits_error=%.9g cached_max_error=%.9g decode_max_error=%.9g tolerance=%g")
    :format(tostring(passed), width, heads, kv_heads, depth, context, vocabulary, steps, initial, final,
        parameter_error, logits_error, cached_error, decode_error, tolerance))
print(("STAGE4 llama_timing_median_ms forward=%.4f backward=%.4f total_step=%.4f")
    :format(median(forward_samples), median(backward_samples), median(step_samples)))
assert(passed, "Llama Stage 4 workload failed")
