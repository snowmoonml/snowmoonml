-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Small staged context-extension prototype: short-context training, ABF
-- (rope_theta increase), then YaRN + partial rotary + layer-wise NoPE, with a
-- fresh optimizer/learning-rate schedule and checkpoint/resume per stage.
-- Usage: luajit benchmarks/stage4/context_extension.lua [cpu|cuda]

local sm = require("snowmoon")
local llama = require("examples.llama.llama_model")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")
local options = { device = device }
local vocabulary, width, heads, kv_heads, head_dim = 16, 16, 2, 1, 8
local intermediate, layers = 16, 2
local batch = 2

local function tokens(values, shape)
    return sm.tensor(values, shape, { device = device, dtype = "int64" })
end

local function base_config(overrides)
    local config = {
        model_type = "llama", vocab_size = vocabulary, hidden_size = width,
        num_attention_heads = heads, num_key_value_heads = kv_heads, head_dim = head_dim,
        intermediate_size = intermediate, num_hidden_layers = layers,
        rms_norm_eps = 1e-5, tie_word_embeddings = true,
    }
    for key, value in pairs(overrides or {}) do config[key] = value end
    return llama.config_from_hf(config)
end

local stages = {
    { name = "short", context = 4, max_position_embeddings = 8, rope_theta = 10000, steps = 12, lr = 0.06 },
    { name = "abf", context = 8, max_position_embeddings = 8, rope_theta = 50000, steps = 12, lr = 0.05 },
    { name = "yarn_nope", context = 8, max_position_embeddings = 8, rope_theta = 50000,
        rope_scaling = { type = "yarn", factor = 2, original_max_position_embeddings = 4 },
        partial_rotary_factor = 0.5, no_rope_layers = { 1, 0 }, steps = 12, lr = 0.04 },
}

local function batch_for(context, offset)
    local xs, ys = {}, {}
    for row = 1, batch do
        for column = 1, context do
            local base = ((row * 3 + column * 2 + offset) % 14) + 1
            xs[#xs + 1] = base
            ys[#ys + 1] = ((base + 1) % 14) + 1
        end
    end
    return tokens(xs, { batch, context }), tokens(ys, { batch, context })
end

local function schedule_for(stage)
    return sm.optim.schedules.warmup_cosine({
        initial_lr = stage.lr / 2, peak_lr = stage.lr, min_lr = stage.lr * 0.1,
        warmup_steps = 2, total_steps = stage.steps,
    })
end

local function loss_for(model, xs, ys, context)
    local logits = model(xs)
    return sm.nn.cross_entropy(logits:reshape({ batch * context, vocabulary }), ys:reshape({ batch * context }))
end

local function train(model, stage, offset, first, last)
    local optimizer = sm.optim.AdamW(model:parameters(), { lr = stage.lr, weight_decay = 0.01 })
    local schedule = schedule_for(stage)
    local xs, ys = batch_for(stage.context, offset)
    local initial = sm.no_grad(function() return loss_for(model, xs, ys, stage.context):get() end)
    local loss = initial
    local completed = first - 1
    for step = first, last do
        optimizer:zero_grad()
        local objective = loss_for(model, xs, ys, stage.context)
        loss = objective:get()
        assert(loss == loss and loss < math.huge, "context extension loss became non-finite")
        objective:backward()
        optimizer:step(schedule(step - 1))
        completed = step
    end
    local final = sm.no_grad(function() return loss_for(model, xs, ys, stage.context):get() end)
    return optimizer, initial, final, completed
end

local function checkpoint_save(path, model, optimizer)
    sm.checkpoint.save(path, { model = model, optimizer = optimizer }, { overwrite = true })
end

local function checkpoint_model_only(path, model)
    sm.checkpoint.save(path, { model = model }, { overwrite = true })
end

local function new_stage_model(stage)
    local normalized = base_config({
        context = stage.context, max_position_embeddings = stage.max_position_embeddings,
        rope_theta = stage.rope_theta, rope_scaling = stage.rope_scaling,
        partial_rotary_factor = stage.partial_rotary_factor, no_rope_layers = stage.no_rope_layers,
    })
    return llama.new(normalized, device)
end

local paths = {}
local function temp_path(name)
    local path = os.tmpname()
    os.remove(path)
    paths[#paths + 1] = path
    return path
end

local stage_results = {}
local function run_stage(index, model, previous_path)
    local stage = stages[index]
    if previous_path ~= nil then
        sm.checkpoint.load(previous_path, { model = model })
    end
    local optimizer, initial, final, completed = train(model, stage, index * 3, 1, stage.steps)
    assert(final < initial, "context-extension stage did not reduce loss: " .. stage.name)
    local path = temp_path(stage.name .. ".chk")
    checkpoint_model_only(path, model)
    stage_results[index] = { initial = initial, final = final, path = path }
    return model, optimizer, completed, path
end

local stage1 = assert(new_stage_model(stages[1]))
local _, _, _, stage1_path = run_stage(1, stage1, nil)

-- Stage 2 A: uninterrupted run from stage 1 weights with fresh optimizer/schedule.
local stage2_a = assert(new_stage_model(stages[2]))
sm.checkpoint.load(stage1_path, { model = stage2_a })
local optimizer_a, initial2, final2, _ = train(stage2_a, stages[2], 6, 1, stages[2].steps)
assert(final2 < initial2, "ABF stage did not reduce loss")

-- Stage 2 B: interrupted run, checkpointed mid-stage and resumed with fresh objects.
local stage2_b = assert(new_stage_model(stages[2]))
sm.checkpoint.load(stage1_path, { model = stage2_b })
local half = math.floor(stages[2].steps / 2)
local optimizer_b, initial_b, _, completed_b = train(stage2_b, stages[2], 6, 1, half)
local resume_path = temp_path("resume.chk")
checkpoint_save(resume_path, stage2_b, optimizer_b)
local stage2_resumed = assert(new_stage_model(stages[2]))
local optimizer_resumed = sm.optim.AdamW(stage2_resumed:parameters(), { lr = stages[2].lr, weight_decay = 0.01 })
sm.checkpoint.load(resume_path, { model = stage2_resumed, optimizer = optimizer_resumed })
local schedule = schedule_for(stages[2])
local xs2, ys2 = batch_for(stages[2].context, 6)
local resumed_loss = nil
for step = completed_b + 1, stages[2].steps do
    optimizer_resumed:zero_grad()
    local objective = loss_for(stage2_resumed, xs2, ys2, stages[2].context)
    objective:backward()
    optimizer_resumed:step(schedule(step - 1))
    resumed_loss = objective:get()
end
local final_b = sm.no_grad(function() return loss_for(stage2_resumed, xs2, ys2, stages[2].context):get() end)
local resume_parameter_error = 0
for index, parameter in ipairs(stage2_a:parameters()) do
    resume_parameter_error = math.max(resume_parameter_error,
        (parameter - stage2_resumed:parameters()[index]):abs():max():get())
end
local tolerance = 1e-5
assert(initial_b > 0 and resumed_loss ~= nil)
assert(math.abs(final2 - final_b) <= tolerance, "resumed stage loss differs from uninterrupted run")
assert(resume_parameter_error <= tolerance, "resumed stage parameters differ from uninterrupted run")

-- Persist stage 2 uninterrupted weights, then start stage 3 with fresh schedule.
local stage2_path = temp_path("abf.chk")
checkpoint_model_only(stage2_path, stage2_a)
local stage3 = assert(new_stage_model(stages[3]))
sm.checkpoint.load(stage2_path, { model = stage3 })
assert(stage3.config.rope_scaling.type == "yarn" and stage3.config.partial_rotary_factor == 0.5)
assert(stage3.config.no_rope_layers[1] == 1 and stage3.config.no_rope_layers[2] == 0)
assert(stage3.rotary:shape()[2] == 4)
local optimizer3, initial3, final3, _ = train(stage3, stages[3], 9, 1, stages[3].steps)
assert(final3 < initial3, "YaRN/NoPE stage did not reduce loss")

for _, path in ipairs(paths) do os.remove(path) end
print(("STAGE4 context_extension_result passed=true device=%s stages=3 short=%.6g->%.6g abf=%.6g->%.6g yarn_nope=%.6g->%.6g resume_parameter_error=%.9g resume_loss_error=%.9g tolerance=%g")
    :format(device, stage_results[1].initial, stage_results[1].final, initial2, final2,
        initial3, final3, resume_parameter_error, math.abs(final2 - final_b), tolerance))
