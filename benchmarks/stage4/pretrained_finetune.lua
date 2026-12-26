-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Real pretrained TinyStories-1M causal-LM fine-tuning parity:
-- loss and selected tied-embedding/attention/MLP/norm gradients compared with
-- an independent PyTorch/Transformers backward fixture.
-- Usage: luajit benchmarks/stage4/pretrained_finetune.lua [cpu|cuda] [model-dir] [fixture-json]

local sm = require("snowmoon")
local gpt_neo = require("examples.tinystories.gpt_neo")
local now = require("benchmarks.clock")
local json = require("snowmoon.core.json")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")
local model_dir = arg[2] or "build/pretrained/tinystories-1m"
local fixture_path = arg[3] or "benchmarks/stage4/tinystories_finetune_reference.json"

local function read_file(path)
    local file = assert(io.open(path, "rb"), "cannot open " .. path)
    local text = file:read("*a")
    file:close()
    return text
end

local function synchronize()
    if device == "cuda" then sm.cuda.synchronize() end
end

local fixture = json.decode(read_file(fixture_path))
assert(type(fixture) == "table" and fixture.model == "roneneldan/TinyStories-1M")
local model = gpt_neo.from_pretrained(model_dir, { device = device, context = 64 })
assert(model.config.tie_word_embeddings and model.wte.weight == model.lm_head.weight,
    "fine-tuning fixture requires tied word embeddings")
local ids = sm.indices(fixture.engine_ids, { 1, #fixture.engine_ids }, { device = device })
local targets = {}
for index = 2, #fixture.engine_ids do targets[#targets + 1] = fixture.engine_ids[index] end
targets = sm.indices(targets, { #targets }, { device = device })
local length = #fixture.engine_ids

-- Warm up CUDA kernel compilation before timing the parity forward/backward.
sm.no_grad(function() model(ids:slice(2, 1, 2)) end)
synchronize()
local forward_start = now()
local logits = model(ids)
local losses = sm.nn.cross_entropy(
    logits:slice(2, 1, length - 1):reshape({ length - 1, model.config.vocab_size }), targets)
synchronize()
local forward_ms = now() - forward_start
local loss_value = losses:get()
local loss_error = math.abs(loss_value - fixture.loss)

synchronize()
local backward_start = now()
losses:backward()
synchronize()
local backward_ms = now() - backward_start

local gradient_tensors = {
    ["transformer.wte.weight"] = model.wte.weight.grad,
    ["transformer.h.0.attn.attention.q_proj.weight"] = model._blocks[1].attention.q_proj.weight.grad,
    ["transformer.h.7.mlp.c_proj.weight"] = model._blocks[8].c_proj.weight.grad,
    ["transformer.ln_f.bias"] = model.ln_f.bias.grad,
}
local gradient_error = 0
for _, sample in ipairs(fixture.gradients) do
    local gradient = assert(gradient_tensors[sample.name], "missing gradient tensor for " .. sample.name)
    local vector = #sample.columns == 1 and sample.columns[1] == 0
    for row_index, row in ipairs(sample.rows) do
        for column_index, column in ipairs(sample.columns) do
            local actual
            if vector then
                actual = gradient:get(row + 1)
            else
                actual = gradient:get(row + 1, column + 1)
            end
            local expected = sample.values[row_index][column_index]
            gradient_error = math.max(gradient_error, math.abs(actual - expected))
        end
    end
end

local parameter_count, all_have_gradients = 0, true
for _, parameter in ipairs(model:parameters()) do
    parameter_count = parameter_count + 1
    if not parameter.grad or not parameter.grad:isfinite():all():get() then
        all_have_gradients = false
    end
end
local tolerance = device == "cuda" and 1e-3 or 5e-4
local optimizer = sm.optim.AdamW(model:parameters(), { lr = 1e-4 })
optimizer:step()
optimizer:zero_grad()
local checkpoint_path = os.tmpname()
os.remove(checkpoint_path)
sm.checkpoint.save(checkpoint_path, { model = model, optimizer = optimizer })
local restored = gpt_neo.from_pretrained(model_dir, { device = device, context = 64 })
local restored_optimizer = sm.optim.AdamW(restored:parameters(), { lr = 1e-4 })
sm.checkpoint.load(checkpoint_path, { model = restored, optimizer = restored_optimizer })
os.remove(checkpoint_path)
local restored_logits = sm.no_grad(function() return restored(ids) end)
local checkpoint_logit_error = (restored_logits - sm.no_grad(function() return model(ids) end)):abs():max():get()
local checkpoint_tied = restored.config.tie_word_embeddings and restored.wte.weight == restored.lm_head.weight
local passed = loss_error <= tolerance and gradient_error <= tolerance and all_have_gradients
    and checkpoint_tied and checkpoint_logit_error <= tolerance
print(("STAGE4 pretrained_finetune_result passed=%s device=%s model=%s revision=%s tokens=%d parameters=%d tied_embeddings=%s loss=%.9g fixture_loss=%.9f loss_error=%.9g gradient_max_error=%.9g all_gradients_finite=%s checkpoint_logit_error=%.9g checkpoint_tied=%s forward_ms=%.3f backward_ms=%.3f tolerance=%g")
    :format(tostring(passed), device, fixture.model, fixture.revision, length, parameter_count,
        tostring(model.config.tie_word_embeddings), loss_value, fixture.loss, loss_error,
        gradient_error, tostring(all_have_gradients), checkpoint_logit_error,
        tostring(checkpoint_tied), forward_ms, backward_ms, tolerance))
assert(passed, "pretrained fine-tuning parity checks failed")
