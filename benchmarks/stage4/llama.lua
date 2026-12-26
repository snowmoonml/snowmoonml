-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Stage 4 Llama-style decoder workload: GQA, RoPE, RMSNorm, SwiGLU,
-- training checkpoint/resume, and KV-cache inference parity/timing.
-- Usage: luajit benchmarks/stage4/llama.lua [cpu|cuda]

local sm = require("snowmoon")
local nn = sm.nn
local llama_model = require("examples.llama.llama_model")
local now = require("benchmarks.clock")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")
local precision = arg[2] or "float32"
assert(precision == "float32" or precision == "bfloat16" or precision == "bfloat16_activations",
    "precision must be float32, bfloat16, or bfloat16_activations")
assert(device == "cuda" or precision == "float32", "mixed precision requires the CUDA device")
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

local model_config = llama_model.config_from_hf({
    model_type = "llama", vocab_size = vocabulary, hidden_size = width,
    num_attention_heads = heads, num_key_value_heads = kv_heads, head_dim = head_dim,
    intermediate_size = intermediate, num_hidden_layers = depth,
    max_position_embeddings = context, context = context,
    rms_norm_eps = epsilon, rope_theta = 10000, tie_word_embeddings = true,
})
local function new_model()
    return llama_model.new(model_config, device)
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
local function with_precision(fn)
    if precision == "bfloat16" then
        return sm.matmul_precision("bfloat16", function()
            return sm.autocast("bfloat16", fn)
        end)
    elseif precision == "bfloat16_activations" then
        return sm.matmul_precision("bfloat16", function()
            return sm.autocast({ activations = "bfloat16" }, fn)
        end)
    end
    return fn()
end
local function loss_for(model)
    return with_precision(function()
        return nn.cross_entropy(model(X):reshape({ batch * time, vocabulary }), Y:reshape({ batch * time }))
    end)
end
local function backward(loss)
    with_precision(function() loss:backward() end)
end

local model = new_model()
local optimizer = sm.optim.AdamW(model:parameters(), { lr = rate, weight_decay = 0.01 })
local function train_step()
    optimizer:zero_grad()
    local loss = loss_for(model)
    backward(loss)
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
    backward(loss)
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
local function inference_forward(model, ids, caches)
    local function run()
        if caches then return model(ids, { caches = caches }) end
        return model(ids)
    end
    return with_precision(run)
end

local logits_error = sm.no_grad(function()
    return (inference_forward(model, X):cast("float32")
        - inference_forward(restored, X):cast("float32")):abs():max():get()
end)

local full_logits = sm.no_grad(function() return inference_forward(model, X) end)
local function new_caches()
    local caches = {}
    for index = 1, depth do
        caches[index] = nn.KVCache({ batch = batch, heads = kv_heads, key_depth = head_dim,
            capacity = context, device = device,
            dtype = precision == "bfloat16_activations" and "bfloat16" or "float32" })
    end
    return caches
end
local caches = new_caches()
local cached_error = sm.no_grad(function()
    local first = inference_forward(model, X:slice(2, 1, 3), caches)
    local second = inference_forward(model, X:slice(2, 4, time), caches)
    local combined = sm.concat({ first:cast("float32"), second:cast("float32") }, 2)
    return (combined - full_logits:cast("float32")):abs():max():get()
end)
local decode_error = sm.no_grad(function()
    local next_token = sm.indices({ 1, 2, 3, 4 }, { batch, 1 }, options)
    local cached = inference_forward(model, next_token, caches)
    local full = inference_forward(model, sm.concat({ X, next_token }, 2))
    return (cached:cast("float32") - full:slice(2, time + 1, time + 1):cast("float32")):abs():max():get()
end)
local tolerance = device == "cuda" and (precision == "bfloat16_activations" and 5e-4 or 5e-5) or 1e-5
local passed = final < initial and parameter_error == 0 and logits_error == 0
    and cached_error <= tolerance and decode_error <= tolerance
print(("STAGE4 llama_result passed=%s device=%s precision=%s config=width:%d,heads:%d,kv_heads:%d,depth:%d,context:%d,vocab:%d steps=%d initial_loss=%.9g final_loss=%.9g checkpoint_parameter_error=%.9g checkpoint_logits_error=%.9g cached_max_error=%.9g decode_max_error=%.9g tolerance=%g")
    :format(tostring(passed), device, precision, width, heads, kv_heads, depth, context, vocabulary, steps, initial, final,
        parameter_error, logits_error, cached_error, decode_error, tolerance))
print(("STAGE4 llama_timing_median_ms forward=%.4f backward=%.4f total_step=%.4f")
    :format(median(forward_samples), median(backward_samples), median(step_samples)))
assert(passed, "Llama Stage 4 workload failed")
