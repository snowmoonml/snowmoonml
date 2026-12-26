-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Stage 4 end-to-end workload using the public TinyGPT cache-aware forward API.
-- Modes: train | resume | inference | all (also internal __resume_child).
-- Usage: luajit benchmarks/stage4/workload.lua [mode] [cpu|cuda] [corpus]

local sm = require("snowmoon")
local now = require("benchmarks.clock")
local shakespeare = require("examples.tiny_gpt.shakespeare_data")
local TinyGPT = require("examples.tiny_gpt.tiny_gpt_model")
local training_checkpoint = require("examples.training_checkpoint")
local reference = require("tests.reference_gpt")

local mode = arg[1] or "all"
local device = arg[2] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")
local corpus_path = mode == "__resume_child" and (arg[7] or "benchmarks/phase0b/corpus.txt")
    or (arg[3] or "benchmarks/phase0b/corpus.txt")

local TRAIN_CONTEXT, TRAIN_WIDTH, TRAIN_HEADS, TRAIN_BATCH = 24, 32, 4, 4
local TRAIN_STEPS, TRAIN_HALF, TRAIN_VALIDATION_BATCHES = 16, 8, 8
local TRAIN_LR, TRAIN_DATA_SEED, TRAIN_VALIDATION_SEED = 0.003, 9137, 1433

local INFER_VOCAB, INFER_CONTEXT, INFER_WIDTH, INFER_HEADS = 64, 32, 32, 4
local INFER_SEQUENCE, INFER_PREFILL = 24, 8
local INFER_DEPTH = INFER_WIDTH / INFER_HEADS
local INFER_TOKENS = {
    { 3, 7, 11, 2, 9, 4, 15, 6, 1, 13, 8, 5, 12, 10, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24 },
    { 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1 },
}

local function synchronize()
    if device == "cuda" then sm.cuda.synchronize() end
end

local function median(samples)
    table.sort(samples)
    return samples[math.floor((#samples + 1) / 2)]
end

local function values(tensor)
    return tensor:to("cpu"):to_table({ flat = true })
end

local function max_abs_diff(a, b)
    assert(#a == #b, "tensor sizes differ")
    local maximum = 0
    for index = 1, #a do
        local delta = math.abs(a[index] - b[index])
        if delta > maximum then maximum = delta end
    end
    return maximum
end

local function memory_summary()
    local lua_kb = collectgarbage("count")
    if device ~= "cuda" then return ("lua_heap_kb=%.1f"):format(lua_kb) end
    local stats = sm.memory.stats()
    return ("lua_heap_kb=%.1f cuda_allocated=%d cuda_reserved=%d cuda_peak_allocated=%d cuda_peak_reserved=%d")
        :format(lua_kb, stats.allocated_bytes, stats.reserved_bytes, stats.peak_allocated_bytes, stats.peak_reserved_bytes)
end

local function new_training_model_optimizer()
    local data = shakespeare(corpus_path)
    local model = TinyGPT(data.vocabulary, TRAIN_CONTEXT, TRAIN_WIDTH, TRAIN_HEADS, device)
    local parameters = model:parameters()
    local optimizer = sm.optim.AdamW(parameters, { lr = TRAIN_LR })
    return data, model, parameters, optimizer
end

local function normalize_precision(precision)
    if precision == true then return "bfloat16" end
    if precision == false or precision == nil then return "float32" end
    assert(precision == "float32" or precision == "bfloat16" or precision == "float16"
        or precision == "bfloat16_activations", "unknown Stage 4 precision: " .. tostring(precision))
    return precision
end

local function loss_for(model, data, inputs, targets, precision)
    precision = normalize_precision(precision)
    local function compute()
        local count = targets:numel()
        return sm.nn.cross_entropy(model(inputs):reshape({ count, data.vocabulary }), targets:reshape({ count }))
    end
    if precision == "bfloat16" then
        return sm.matmul_precision("bfloat16", function()
            return sm.autocast("bfloat16", compute)
        end)
    elseif precision == "bfloat16_activations" then
        return sm.matmul_precision("bfloat16", function()
            return sm.autocast({ activations = "bfloat16" }, compute)
        end)
    elseif precision == "float16" then
        return sm.autocast("float16", compute)
    end
    return compute()
end

local function backward_with_precision(objective, precision)
    if precision == "bfloat16" then
        sm.matmul_precision("bfloat16", function() objective:backward() end)
    elseif precision == "bfloat16_activations" then
        sm.matmul_precision("bfloat16", function()
            sm.autocast({ activations = "bfloat16" }, function() objective:backward() end)
        end)
    else
        objective:backward()
    end
end

local function validation_loss(model, data, precision)
    precision = normalize_precision(precision)
    local next_batch = data:batches("validation", TRAIN_BATCH, TRAIN_CONTEXT, TRAIN_VALIDATION_SEED, device)
    local sum = 0
    for _ = 1, TRAIN_VALIDATION_BATCHES do
        local inputs, targets = next_batch()
        sum = sum + sm.no_grad(function() return loss_for(model, data, inputs, targets, precision):get() end)
    end
    return sum / TRAIN_VALIDATION_BATCHES
end

local function optimizer_update(objective, optimizer, precision, scaler)
    precision = normalize_precision(precision)
    if precision == "float16" then
        local scaled = scaler:scale(objective)
        scaled:backward()
        local applied = scaler:step(optimizer)
        assert(applied, "float16 optimizer step was skipped due to non-finite gradients")
        return objective
    else
        backward_with_precision(objective, precision)
    end
    optimizer:step()
    return objective
end

local function train_step(model, data, optimizer, batch, precision, scaler)
    precision = normalize_precision(precision)
    local inputs, targets = batch()
    optimizer:zero_grad()
    synchronize()
    local start = now()
    local objective = loss_for(model, data, inputs, targets, precision)
    local value = objective:get()
    synchronize()
    local forward = now() - start
    start = now()
    if precision == "float16" then
        local scaled = scaler:scale(objective)
        scaled:backward()
        synchronize()
        local backward = now() - start
        start = now()
        local applied = scaler:step(optimizer)
        assert(applied, "float16 optimizer step was skipped due to non-finite gradients")
        synchronize()
        return value, forward, backward, now() - start
    else
        backward_with_precision(objective, precision)
    end
    synchronize()
    local backward = now() - start
    start = now()
    optimizer:step()
    synchronize()
    local optimizer_time = now() - start
    return value, forward, backward, optimizer_time
end

local function train_worker(kind, input_path, output_path, result_path, precision)
    precision = normalize_precision(precision)
    local mixed = precision ~= "float32"
    local fp16 = precision == "float16"
    if mixed then assert(device == "cuda", precision .. " training requires cuda") end
    local data, model, parameters, optimizer = new_training_model_optimizer()
    local scaler = fp16 and sm.optim.GradScaler({ initial_scale = 4096, growth_interval = 8 }) or nil
    local completed = 0
    if kind == "resume" then
        completed = training_checkpoint.load(input_path, parameters, optimizer)
        if scaler then sm.checkpoint.load(input_path .. ".scaler", { scaler = scaler }) end
    end
    local first = completed + 1
    local last = kind == "part1" and TRAIN_HALF or TRAIN_STEPS
    local batch = data:batches("train", TRAIN_BATCH, TRAIN_CONTEXT, TRAIN_DATA_SEED, device, completed)
    local losses = {}
    for _ = first, last do
        local inputs, targets = batch()
        optimizer:zero_grad()
        local objective = loss_for(model, data, inputs, targets, precision)
        local value = objective:get()
        assert(value == value and value < math.huge, "training loss became non-finite")
        optimizer_update(objective, optimizer, precision, scaler)
        if mixed and _ == first then
            for _, parameter in ipairs(parameters) do
                assert(parameter:dtype() == "float32", precision .. " training changed a master weight dtype")
                assert(parameter.grad and parameter.grad:dtype() == "float32",
                    precision .. " training produced a non-float32 gradient")
            end
        end
        losses[#losses + 1] = value
    end
    local final_validation = validation_loss(model, data, precision)
    training_checkpoint.save(output_path, parameters, optimizer, last)
    if scaler then sm.checkpoint.save(output_path .. ".scaler", { scaler = scaler }) end
    local out = assert(io.open(result_path, "w"))
    out:write(("step=%d\nloss=%.9g\nvalidation=%.9g\n")
        :format(last, losses[#losses] or 0, final_validation))
    if scaler then
        out:write(("scale=%.9g\ngrowth_tracker=%d\n"):format(scaler:get_scale(), scaler:state_dict().growth_tracker))
    end
    out:close()
end

local function read_result(path)
    local result = {}
    for line in assert(io.open(path, "r")):lines() do
        local key, value = line:match("^(%w+)=(.*)$")
        if key then result[key] = tonumber(value) end
    end
    return result
end

local function command_quote(value)
    return "'" .. value:gsub("'", "'\\''") .. "'"
end

local function run_child(kind, input_path, output_path, result_path, precision)
    local interpreter = arg[-1] or "luajit"
    local script = arg[0]
    local command = string.format("%s %s __resume_child %s %s %s %s %s %s %s",
        command_quote(interpreter), command_quote(script), device, kind,
        command_quote(input_path or "-"), command_quote(output_path), command_quote(result_path),
        command_quote(corpus_path), command_quote(precision or "float32"))
    local first, _, code = os.execute(command)
    if first ~= true and first ~= 0 and code ~= 0 then error("resume worker failed: " .. kind) end
end

local function compare_checkpoints(path_a, path_b)
    local function load(path)
        local _, _, parameters, optimizer = new_training_model_optimizer()
        local step = training_checkpoint.load(path, parameters, optimizer)
        local parameter_values, optimizer_values = {}, {}
        for index, parameter in ipairs(parameters) do parameter_values[index] = values(parameter) end
        local state = optimizer:state_dict().states
        for index, entry in ipairs(state) do
            assert(entry and entry.step, "missing optimizer state")
            optimizer_values[#optimizer_values + 1] = values(entry.first)
            optimizer_values[#optimizer_values + 1] = values(entry.second)
        end
        return step, parameter_values, optimizer_values
    end
    local step_a, params_a, opt_a = load(path_a)
    local step_b, params_b, opt_b = load(path_b)
    local parameter_error, optimizer_error = 0, 0
    for index = 1, #params_a do
        parameter_error = math.max(parameter_error, max_abs_diff(params_a[index], params_b[index]))
    end
    for index = 1, #opt_a do
        optimizer_error = math.max(optimizer_error, max_abs_diff(opt_a[index], opt_b[index]))
    end
    assert(#opt_a == #opt_b and step_a == step_b, "resume final shape/step mismatch")
    return step_a, parameter_error, optimizer_error
end

local function run_resume(precision, label, tolerance_override)
    local prefix = os.tmpname()
    os.remove(prefix)
    local final_uninterrupted = prefix .. ".uninterrupted.chk"
    local mid = prefix .. ".mid.chk"
    local final_resumed = prefix .. ".resumed.chk"
    local result_uninterrupted = prefix .. ".uninterrupted.result"
    local result_resumed = prefix .. ".resumed.result"
    run_child("uninterrupted", nil, final_uninterrupted, result_uninterrupted, precision)
    run_child("part1", nil, mid, prefix .. ".part1.result", precision)
    run_child("resume", mid, final_resumed, result_resumed, precision)
    local step_a, parameter_error, optimizer_error = compare_checkpoints(final_uninterrupted, final_resumed)
    local result_a, result_b = read_result(result_uninterrupted), read_result(result_resumed)
    local loss_error = math.abs((result_a.loss or 0) - (result_b.loss or 0))
    local validation_error = math.abs((result_a.validation or 0) - (result_b.validation or 0))
    local scale_error = math.abs((result_a.scale or 0) - (result_b.scale or 0))
    local tracker_error = math.abs((result_a.growth_tracker or 0) - (result_b.growth_tracker or 0))
    local tolerance = tolerance_override or (device == "cuda" and 5e-5 or 2e-6)
    local passed = step_a == TRAIN_STEPS and parameter_error <= tolerance
        and optimizer_error <= tolerance and loss_error <= tolerance and validation_error <= tolerance
        and scale_error <= tolerance and tracker_error <= tolerance
    print(("STAGE4 %s passed=%s device=%s precision=%s dataset_identity=%s steps=%d fresh_process_workers=3 parameter_max_error=%.9g optimizer_max_error=%.9g loss_error=%.9g validation_error=%.9g scale_error=%.9g growth_tracker_error=%.9g tolerance=%g")
        :format(label, tostring(passed), device, precision or "float32", shakespeare(corpus_path):fingerprint(), step_a, parameter_error,
            optimizer_error, loss_error, validation_error, scale_error, tracker_error, tolerance))
    for _, path in ipairs({ final_uninterrupted, mid, final_resumed, result_uninterrupted, result_resumed,
        prefix .. ".part1.result", final_uninterrupted .. ".scaler", mid .. ".scaler", final_resumed .. ".scaler" }) do
        os.remove(path)
    end
    assert(passed, label .. " parity exceeded tolerance")
end

local function run_train()
    local data, model, _, optimizer = new_training_model_optimizer()
    local initial_loss = validation_loss(model, data, "float32")
    local batch = data:batches("train", TRAIN_BATCH, TRAIN_CONTEXT, TRAIN_DATA_SEED, device)
    local forward_samples, backward_samples, optimizer_samples, losses = {}, {}, {}, {}
    local total_tokens, total_time = 0, 0
    for step = 1, TRAIN_STEPS do
        local loss, forward, backward, optimizer_time = train_step(model, data, optimizer, batch, "float32")
        losses[step], forward_samples[step], backward_samples[step], optimizer_samples[step] =
            loss, forward, backward, optimizer_time
        total_tokens = total_tokens + TRAIN_BATCH * TRAIN_CONTEXT
        total_time = total_time + forward + backward + optimizer_time
        assert(loss == loss and loss < math.huge, "training loss became non-finite")
    end
    local final_loss = validation_loss(model, data, "float32")
    local initial_train_avg, final_train_avg = 0, 0
    for step = 1, 3 do initial_train_avg = initial_train_avg + losses[step] end
    for step = TRAIN_STEPS - 2, TRAIN_STEPS do final_train_avg = final_train_avg + losses[step] end
    initial_train_avg, final_train_avg = initial_train_avg / 3, final_train_avg / 3
    local passed = final_loss < initial_loss
    print(("STAGE4 train device=%s dtype=float32 config=context:%d,width:%d,heads:%d,batch:%d,steps:%d,lr:%g,seed:%d corpus_bytes:%d vocabulary:%d")
        :format(device, TRAIN_CONTEXT, TRAIN_WIDTH, TRAIN_HEADS, TRAIN_BATCH, TRAIN_STEPS, TRAIN_LR,
            TRAIN_DATA_SEED, data.training_bytes + data.validation_bytes, data.vocabulary))
    print(("STAGE4 train_result passed_loss_decrease=%s device=%s precision=float32 dataset_identity=%s steps=%d validation_initial=%.6f validation_final=%.6f train_initial_avg=%.6f train_final_avg=%.6f")
        :format(tostring(passed), device, data:fingerprint(), TRAIN_STEPS, initial_loss, final_loss,
            initial_train_avg, final_train_avg))
    print(("STAGE4 train_timing_median_ms forward=%.3f backward=%.3f optimizer=%.3f total_step=%.3f tokens_per_sec=%.2f")
        :format(median(forward_samples), median(backward_samples), median(optimizer_samples),
            median(forward_samples) + median(backward_samples) + median(optimizer_samples),
            total_tokens / (total_time / 1000)))
    print(("STAGE4 train_memory %s"):format(memory_summary()))
    assert(passed, "Stage 4 GPT validation loss did not decrease")
end

local function reference_weights(model)
    return {
        tokens = values(model.tokens.weight), positions = values(model.positions.weight),
        attention_gain = values(model.attention_norm.weight), attention_bias = values(model.attention_norm.bias),
        qkv = values(model.attention._qkv.weight), qkv_bias = values(model.attention._qkv.bias),
        project = values(model.attention._project.weight), project_bias = values(model.attention._project.bias),
        feed_gain = values(model.feed_norm.weight), feed_bias = values(model.feed_norm.bias),
        expand = values(model.expand.weight), expand_bias = values(model.expand.bias),
        contract = values(model.contract.weight), contract_bias = values(model.contract.bias),
        final_gain = values(model.final_norm.weight), final_bias = values(model.final_norm.bias),
        head = values(model.head.weight), head_bias = values(model.head.bias),
    }
end

local function run_precision_training(precision, label, resume_label, tone_tolerance)
    assert(device == "cuda", "Stage 4 " .. precision .. " workload requires cuda")
    local data, model, parameters, optimizer = new_training_model_optimizer()
    local scaler = precision == "float16" and sm.optim.GradScaler({ initial_scale = 4096, growth_interval = 8 }) or nil
    local initial_loss = validation_loss(model, data, precision)
    local batch = data:batches("train", TRAIN_BATCH, TRAIN_CONTEXT, TRAIN_DATA_SEED, device)
    local forward_samples, backward_samples, optimizer_samples, losses = {}, {}, {}, {}
    local total_tokens, total_time = 0, 0
    for step = 1, TRAIN_STEPS do
        local loss, forward, backward, optimizer_time = train_step(model, data, optimizer, batch, precision, scaler)
        losses[step], forward_samples[step], backward_samples[step], optimizer_samples[step] =
            loss, forward, backward, optimizer_time
        total_tokens = total_tokens + TRAIN_BATCH * TRAIN_CONTEXT
        total_time = total_time + forward + backward + optimizer_time
        assert(loss == loss and loss < math.huge, precision .. " training loss became non-finite")
        if step == 1 then
            for _, parameter in ipairs(parameters) do
                assert(parameter:dtype() == "float32", precision .. " training changed a master weight dtype")
                assert(parameter.grad and parameter.grad:dtype() == "float32",
                    precision .. " training produced a non-float32 gradient")
            end
        end
    end
    local final_loss = validation_loss(model, data, precision)
    local initial_train_avg, final_train_avg = 0, 0
    for step = 1, 3 do initial_train_avg = initial_train_avg + losses[step] end
    for step = TRAIN_STEPS - 2, TRAIN_STEPS do final_train_avg = final_train_avg + losses[step] end
    initial_train_avg, final_train_avg = initial_train_avg / 3, final_train_avg / 3
    local passed = final_loss < initial_loss
    local probe
    if precision == "bfloat16" then
        probe = sm.autocast("bfloat16", function()
            return sm.nn.gelu(sm.ones({ 2, 2 }, { device = device }), "none")
        end)
        assert(probe:dtype() == "bfloat16", "bfloat16 autocast probe did not produce bfloat16")
    elseif precision == "bfloat16_activations" then
        probe = sm.autocast({ activations = "bfloat16" }, function()
            return sm.nn.Linear(2, 2, 41, device)(sm.ones({ 2, 2 }, { device = device }))
        end)
        assert(probe:dtype() == "bfloat16", "bfloat16 activation probe did not produce bfloat16")
    else
        probe = sm.autocast("float16", function()
            return sm.nn.Linear(2, 2, 41, device)(sm.ones({ 2, 2 }, { device = device }))
        end)
        assert(probe:dtype() == "float16", "float16 autocast probe did not produce float16")
    end
    local autocast_label = precision == "bfloat16_activations" and "bfloat16" or precision
    local matmul_label = (precision == "bfloat16" or precision == "bfloat16_activations") and "bfloat16" or precision
    local activation_label = precision == "bfloat16_activations" and "bfloat16"
        or (precision == "float16" and "float16" or "float32")
    print(("STAGE4 %s device=%s autocast=%s matmul_precision=%s activation_storage=%s master_dtype=float32 gradient_scaling=%s config=context:%d,width:%d,heads:%d,batch:%d,steps:%d,lr:%g,seed:%d probe_dtype=%s")
        :format(label, device, autocast_label, matmul_label, activation_label,
            scaler and "GradScaler" or "none", TRAIN_CONTEXT, TRAIN_WIDTH,
            TRAIN_HEADS, TRAIN_BATCH, TRAIN_STEPS, TRAIN_LR, TRAIN_DATA_SEED, probe:dtype()))
    print(("STAGE4 %s_result passed_loss_decrease=%s device=%s precision=%s dataset_identity=%s steps=%d validation_initial=%.6f validation_final=%.6f train_initial_avg=%.6f train_final_avg=%.6f")
        :format(label, tostring(passed), device, precision, data:fingerprint(), TRAIN_STEPS,
            initial_loss, final_loss, initial_train_avg, final_train_avg))
    print(("STAGE4 %s_timing_median_ms forward=%.3f backward=%.3f optimizer=%.3f total_step=%.3f tokens_per_sec=%.2f")
        :format(label, median(forward_samples), median(backward_samples), median(optimizer_samples),
            median(forward_samples) + median(backward_samples) + median(optimizer_samples),
            total_tokens / (total_time / 1000)))
    print(("STAGE4 %s_memory %s"):format(label, memory_summary()))
    if scaler then
        print(("STAGE4 %s_scaler scale=%.9g growth_tracker=%d"):format(
            label, scaler:get_scale(), scaler:state_dict().growth_tracker))
    end
    assert(passed, "Stage 4 " .. precision .. " validation loss did not decrease")
    run_resume(precision, resume_label or (label .. "_resume_result"), tone_tolerance or 5e-4)
end

local function run_mixed()
    run_precision_training("bfloat16", "mixed_train", "mixed_resume_result", 5e-4)
end

local function run_fp16()
    run_precision_training("float16", "fp16_train", "fp16_resume_result", 5e-4)
end

local function run_inference()
    local model = TinyGPT(INFER_VOCAB, INFER_CONTEXT, INFER_WIDTH, INFER_HEADS, device)
    local flattened = {}
    for _, row in ipairs(INFER_TOKENS) do
        for _, token in ipairs(row) do flattened[#flattened + 1] = token end
    end
    local ids = sm.indices(flattened, { 2, INFER_SEQUENCE }, { device = device })
    local full = sm.no_grad(function() return model(ids) end)
    local cache = sm.nn.KVCache({ batch = 2, heads = INFER_HEADS, capacity = INFER_CONTEXT,
        key_depth = INFER_DEPTH, value_depth = INFER_DEPTH, device = device })
    local chunks = {}
    local function append(start, last)
        chunks[#chunks + 1] = sm.no_grad(function()
            return model(ids:slice(2, start, last), { cache = cache })
        end)
        local actual = chunks[#chunks]
        local expected = full:slice(2, start, last)
        return (actual - expected):abs():max():get()
    end
    local parity_error = append(1, INFER_PREFILL)
    for position = INFER_PREFILL + 1, INFER_SEQUENCE do
        parity_error = math.max(parity_error, append(position, position))
    end
    local cached = sm.concat(chunks, 2)
    assert(cache:length() == INFER_SEQUENCE, "cache length mismatch")
    local weights = reference_weights(model)
    local labels = { INFER_TOKENS[1], INFER_TOKENS[2] }
    local _, reference_logits = reference(INFER_TOKENS, labels, weights, INFER_WIDTH, INFER_HEADS)
    local reference_error = max_abs_diff(values(cached:contiguous()), reference_logits)
    cache:reset()
    local reset_output = sm.no_grad(function()
        return model(ids:slice(2, 1, INFER_PREFILL), { cache = cache })
    end)
    local reset_error = (reset_output - full:slice(2, 1, INFER_PREFILL)):abs():max():get()
    local tolerance = device == "cuda" and 1e-4 or 2e-5

    local padded_rows = { {}, {} }
    local mask_values = {}
    local valid_lengths = { 20, 15 }
    for row = 1, 2 do
        for position = 1, INFER_SEQUENCE do
            local valid = position <= valid_lengths[row]
            padded_rows[row][position] = valid and INFER_TOKENS[row][position] or 1
            mask_values[#mask_values + 1] = valid and 0 or 1
        end
    end
    local padded_flat = {}
    for row = 1, 2 do
        for position = 1, INFER_SEQUENCE do padded_flat[#padded_flat + 1] = padded_rows[row][position] end
    end
    local padded_ids = sm.indices(padded_flat, { 2, INFER_SEQUENCE }, { device = device })
    local padding_mask = sm.tensor(mask_values, { 2, INFER_SEQUENCE }, { device = device })
    local masked_full = sm.no_grad(function()
        return model(padded_ids, { padding_mask = padding_mask })
    end)
    local masked_prefix_error = 0
    for row = 1, 2 do
        local length = valid_lengths[row]
        local prefix = sm.no_grad(function()
            return model(padded_ids:slice(1, row, row):slice(2, 1, length))
        end)
        masked_prefix_error = math.max(masked_prefix_error,
            max_abs_diff(values(masked_full:select(1, row):slice(1, 1, length)),
                values(prefix:select(1, 1))))
    end
    local masked_cache = sm.nn.KVCache({ batch = 2, heads = INFER_HEADS, capacity = INFER_CONTEXT,
        key_depth = INFER_DEPTH, value_depth = INFER_DEPTH, device = device })
    local masked_chunks = {}
    local function append_masked(start, last)
        masked_chunks[#masked_chunks + 1] = sm.no_grad(function()
            return model(padded_ids:slice(2, start, last), { cache = masked_cache,
                padding_mask = padding_mask:slice(2, 1, last) })
        end)
    end
    append_masked(1, INFER_PREFILL)
    for position = INFER_PREFILL + 1, INFER_SEQUENCE do append_masked(position, position) end
    local masked_cached = sm.concat(masked_chunks, 2)
    local masked_parity_error = max_abs_diff(values(masked_cached:contiguous()), values(masked_full:contiguous()))
    local passed = parity_error <= tolerance and reference_error <= tolerance and reset_error <= tolerance
        and masked_parity_error <= tolerance and masked_prefix_error <= tolerance
    print(("STAGE4 inference_result passed=%s device=%s precision=float32 config=batch:2,context:%d,width:%d,heads:%d,sequence:%d,prefill:%d,capacity:%d parity_max_error=%.9g reference_max_error=%.9g reset_max_error=%.9g masked_parity_error=%.9g" ..
        " masked_prefix_error=%.9g tolerance=%g")
        :format(tostring(passed), device, INFER_CONTEXT, INFER_WIDTH, INFER_HEADS, INFER_SEQUENCE, INFER_PREFILL,
            INFER_CONTEXT, parity_error, reference_error, reset_error, masked_parity_error,
            masked_prefix_error, tolerance))

    local prefill_samples, decode_samples = {}, {}
    for _ = 1, 5 do
        local timing_cache = sm.nn.KVCache({ batch = 2, heads = INFER_HEADS, capacity = INFER_CONTEXT,
            key_depth = INFER_DEPTH, value_depth = INFER_DEPTH, device = device })
        synchronize()
        local start = now()
        sm.no_grad(function() model(ids:slice(2, 1, INFER_PREFILL), { cache = timing_cache }) end)
        synchronize()
        prefill_samples[#prefill_samples + 1] = now() - start
        local decode_total = 0
        for position = INFER_PREFILL + 1, INFER_SEQUENCE do
            synchronize()
            local token_start = now()
            sm.no_grad(function() model(ids:slice(2, position, position), { cache = timing_cache }) end)
            synchronize()
            decode_total = decode_total + (now() - token_start)
        end
        decode_samples[#decode_samples + 1] = decode_total / (INFER_SEQUENCE - INFER_PREFILL)
    end
    local prefill_ms, decode_ms = median(prefill_samples), median(decode_samples)
    local kv_bytes = 2 * 2 * INFER_HEADS * INFER_CONTEXT * INFER_DEPTH * 4
    print(("STAGE4 inference_timing_median_ms prefill_batch2=%.4f decode_per_token_batch2=%.4f prefill_tokens_per_sec=%.2f decode_tokens_per_sec=%.2f")
        :format(prefill_ms, decode_ms, 2 * INFER_PREFILL / (prefill_ms / 1000), 2 / (decode_ms / 1000)))
    print(("STAGE4 inference_memory kv_cache_bytes=%d %s"):format(kv_bytes, memory_summary()))
    assert(passed, "Stage 4 cached inference parity exceeded tolerance")
end

if mode == "__resume_child" then
    train_worker(arg[3], arg[4], arg[5], arg[6], arg[8])
    return
end
if mode == "train" then run_train() return end
if mode == "resume" then run_resume("float32", "resume_result") return end
if mode == "inference" then run_inference() return end
if mode == "mixed" then run_mixed() return end
if mode == "fp16" then run_fp16() return end
if mode == "bfloat16_activations" then
    if device ~= "cuda" then
        print("STAGE4 bfloat16_activations_skipped reason=bfloat16_activation_storage_requires_cuda")
        return
    end
    run_precision_training("bfloat16_activations", "bfloat16_activations_train",
        "bfloat16_activations_resume_result", 5e-4)
    return
end
assert(mode == "all", "unknown Stage 4 mode: " .. tostring(mode))
run_train()
run_resume("float32", "resume_result")
run_inference()
if device == "cuda" then
    run_mixed()
    run_fp16()
else
    print("STAGE4 mixed_skipped reason=bfloat16_autocast_requires_cuda")
    print("STAGE4 fp16_skipped reason=float16_autocast_requires_cuda")
end
