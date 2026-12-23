-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Phase 0B minimal reference workloads using existing Snowmoon capabilities.
-- Modes: train | resume | inference | micro | all
-- Usage: luajit benchmarks/phase0b/workloads.lua [mode] [cpu|cuda]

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

local TRAIN_CONTEXT, TRAIN_WIDTH, TRAIN_HEADS, TRAIN_BATCH = 16, 32, 4, 2
local TRAIN_STEPS, TRAIN_HALF, TRAIN_VALIDATION_BATCHES = 12, 6, 8
local TRAIN_LR, TRAIN_DATA_SEED, TRAIN_VALIDATION_SEED = 0.003, 9137, 1433

local INFER_CONTEXT, INFER_WIDTH, INFER_HEADS = 16, 16, 2
local INFER_SEQUENCE = 12
local INFER_PREFILL = 4
local INFER_TOKENS = { 3, 7, 11, 2, 9, 4, 15, 6, 1, 13, 8, 5 }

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

local function state_tensor_values(tensor)
    return values(tensor)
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

local function loss_for(model, data, inputs, targets)
    local count = targets:numel()
    return sm.nn.cross_entropy(model(inputs):reshape({ count, data.vocabulary }), targets:reshape({ count }))
end

local function validation_loss(model, data)
    local next_batch = data:batches("validation", TRAIN_BATCH, TRAIN_CONTEXT, TRAIN_VALIDATION_SEED, device)
    local sum = 0
    for _ = 1, TRAIN_VALIDATION_BATCHES do
        local inputs, targets = next_batch()
        sum = sum + sm.no_grad(function() return loss_for(model, data, inputs, targets):get() end)
    end
    return sum / TRAIN_VALIDATION_BATCHES
end

local function train_step(model, data, optimizer, batch)
    local inputs, targets = batch()
    optimizer:zero_grad()
    synchronize()
    local start = now()
    local objective = loss_for(model, data, inputs, targets)
    synchronize()
    local forward = now() - start
    start = now()
    objective:backward()
    synchronize()
    local backward = now() - start
    start = now()
    optimizer:step()
    synchronize()
    local optimizer_time = now() - start
    return objective:get(), forward, backward, optimizer_time
end

local function run_train()
    local data, model, _, optimizer = new_training_model_optimizer()
    local initial_loss = validation_loss(model, data)
    local batch = data:batches("train", TRAIN_BATCH, TRAIN_CONTEXT, TRAIN_DATA_SEED, device)
    local forward_samples, backward_samples, optimizer_samples, losses = {}, {}, {}, {}
    local total_tokens, total_time = 0, 0
    for step = 1, TRAIN_STEPS do
        local loss, forward, backward, optimizer_time = train_step(model, data, optimizer, batch)
        losses[step], forward_samples[step], backward_samples[step], optimizer_samples[step] =
            loss, forward, backward, optimizer_time
        total_tokens = total_tokens + TRAIN_BATCH * TRAIN_CONTEXT
        total_time = total_time + forward + backward + optimizer_time
        assert(loss == loss and loss < math.huge, "training loss became non-finite")
    end
    local final_loss = validation_loss(model, data)
    local initial_train_avg, final_train_avg = 0, 0
    for step = 1, 3 do initial_train_avg = initial_train_avg + losses[step] end
    for step = TRAIN_STEPS - 2, TRAIN_STEPS do final_train_avg = final_train_avg + losses[step] end
    initial_train_avg, final_train_avg = initial_train_avg / 3, final_train_avg / 3
    local passed = final_loss < initial_loss
    print(("PHASE0B train device=%s dtype=float32 config=context:%d,width:%d,heads:%d,batch:%d,steps:%d,lr:%g,seed:%d corpus_bytes:%d vocabulary:%d")
        :format(device, TRAIN_CONTEXT, TRAIN_WIDTH, TRAIN_HEADS, TRAIN_BATCH, TRAIN_STEPS, TRAIN_LR,
            TRAIN_DATA_SEED, data.training_bytes + data.validation_bytes, data.vocabulary))
    print(("PHASE0B train_result passed_loss_decrease=%s validation_initial=%.6f validation_final=%.6f train_initial_avg=%.6f train_final_avg=%.6f")
        :format(tostring(passed), initial_loss, final_loss, initial_train_avg, final_train_avg))
    print(("PHASE0B train_timing_median_ms forward=%.3f backward=%.3f optimizer=%.3f total_step=%.3f range_forward=%.3f..%.3f range_backward=%.3f..%.3f range_optimizer=%.3f..%.3f tokens_per_sec=%.2f")
        :format(median(forward_samples), median(backward_samples), median(optimizer_samples),
            median(forward_samples) + median(backward_samples) + median(optimizer_samples),
            math.min(unpack(forward_samples)), math.max(unpack(forward_samples)),
            math.min(unpack(backward_samples)), math.max(unpack(backward_samples)),
            math.min(unpack(optimizer_samples)), math.max(unpack(optimizer_samples)),
            total_tokens / (total_time / 1000)))
    print("PHASE0B train_memory " .. memory_summary())
    assert(passed, "small GPT validation loss did not decrease")
    return true
end

local function train_worker(kind, input_path, output_path, result_path)
    local data, model, parameters, optimizer = new_training_model_optimizer()
    local completed = 0
    if kind == "resume" then
        completed = training_checkpoint.load(input_path, parameters, optimizer)
    end
    local first = completed + 1
    local last = kind == "part1" and TRAIN_HALF or TRAIN_STEPS
    local batch = data:batches("train", TRAIN_BATCH, TRAIN_CONTEXT, TRAIN_DATA_SEED, device, completed)
    local losses = {}
    for step = first, last do
        local inputs, targets = batch()
        optimizer:zero_grad()
        local objective = loss_for(model, data, inputs, targets)
        local value = objective:get()
        assert(value == value and value < math.huge, "resume training loss became non-finite")
        objective:backward()
        optimizer:step()
        losses[#losses + 1] = value
    end
    local final_step = completed + #losses
    training_checkpoint.save(output_path, parameters, optimizer, final_step)
    local final_validation = validation_loss(model, data)
    local out = assert(io.open(result_path, "w"))
    out:write(("step=%d\nloss=%.9g\nvalidation=%.9g\nlast_train=%.9g\n")
        :format(final_step, losses[#losses] or 0, final_validation, losses[#losses] or 0))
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

local function run_child(kind, input_path, output_path, result_path)
    local interpreter = arg[-1] or "luajit"
    local script = arg[0]
    local command = string.format("%s %s __resume_child %s %s %s %s %s %s",
        command_quote(interpreter), command_quote(script), device, kind,
        command_quote(input_path or "-"), command_quote(output_path), command_quote(result_path),
        command_quote(corpus_path))
    local first, _, code = os.execute(command)
    if first ~= true and first ~= 0 and code ~= 0 then error("resume worker failed: " .. kind) end
end

local function compare_checkpoints(path_a, path_b)
    local function load(path)
        local data, model, parameters, optimizer = new_training_model_optimizer()
        local step = training_checkpoint.load(path, parameters, optimizer)
        local parameter_values, optimizer_values = {}, {}
        for index, parameter in ipairs(parameters) do parameter_values[index] = values(parameter) end
        local state = optimizer:state_dict().states
        for index, entry in ipairs(state) do
            assert(entry and entry.step, "missing optimizer state")
            optimizer_values[#optimizer_values + 1] = state_tensor_values(entry.first)
            optimizer_values[#optimizer_values + 1] = state_tensor_values(entry.second)
        end
        return step, model, data, parameter_values, optimizer_values
    end
    local step_a, _, _, params_a, opt_a = load(path_a)
    local step_b, _, _, params_b, opt_b = load(path_b)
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

local function run_resume()
    local prefix = os.tmpname()
    os.remove(prefix)
    local final_uninterrupted = prefix .. ".uninterrupted.chk"
    local mid = prefix .. ".mid.chk"
    local final_resumed = prefix .. ".resumed.chk"
    local result_uninterrupted = prefix .. ".uninterrupted.result"
    local result_resumed = prefix .. ".resumed.result"
    run_child("uninterrupted", nil, final_uninterrupted, result_uninterrupted)
    run_child("part1", nil, mid, prefix .. ".part1.result")
    run_child("resume", mid, final_resumed, result_resumed)
    local step_a, parameter_error, optimizer_error = compare_checkpoints(final_uninterrupted, final_resumed)
    local result_a, result_b = read_result(result_uninterrupted), read_result(result_resumed)
    local loss_error = math.abs((result_a.last_train or 0) - (result_b.last_train or 0))
    local validation_error = math.abs((result_a.validation or 0) - (result_b.validation or 0))
    local tolerance = device == "cuda" and 2e-5 or 2e-6
    local passed = step_a == TRAIN_STEPS and parameter_error <= tolerance
        and optimizer_error <= tolerance and loss_error <= tolerance and validation_error <= tolerance
    print(("PHASE0B resume_result passed=%s steps=%d fresh_process_workers=3 parameter_max_error=%.9g optimizer_max_error=%.9g loss_error=%.9g validation_error=%.9g tolerance=%g")
        :format(tostring(passed), step_a, parameter_error, optimizer_error, loss_error, validation_error, tolerance))
    os.remove(final_uninterrupted); os.remove(mid); os.remove(final_resumed)
    os.remove(result_uninterrupted); os.remove(result_resumed)
    os.remove(prefix .. ".part1.result")
    assert(passed, "checkpoint resume parity exceeded tolerance")
    return true
end

local function build_inference_model()
    local model = TinyGPT(64, INFER_CONTEXT, INFER_WIDTH, INFER_HEADS, device)
    return model
end

local function inference_reference_weights(model)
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

local function cached_forward(model, ids, cache)
    local batch, time = unpack(ids:shape())
    local offset = cache:length()
    local position_ids = model.position_ids:slice(1, offset + 1, offset + time)
    local hidden = model.tokens(ids) + model.positions(position_ids)
    hidden = hidden + model.attention(model.attention_norm(hidden), { cache = cache })
    local flat = model.feed_norm(hidden):reshape({ batch * time, model.width })
    local residual = model.contract(sm.nn.gelu(model.expand(flat))):reshape({ batch, time, model.width })
    local output = model.final_norm(hidden + residual):reshape({ batch * time, model.width })
    return model.head(output):reshape({ batch, time, model.vocabulary })
end

local function run_inference()
    local model = build_inference_model()
    local tokens = {}
    for index = 1, INFER_SEQUENCE do tokens[index] = INFER_TOKENS[index] end
    local ids = sm.indices(tokens, { 1, INFER_SEQUENCE }, { device = device })
    local uncached = sm.no_grad(function() return model(ids) end)
    local cache = sm.nn.KVCache({ batch = 1, heads = INFER_HEADS, capacity = INFER_CONTEXT,
        key_depth = INFER_WIDTH / INFER_HEADS, value_depth = INFER_WIDTH / INFER_HEADS, device = device })
    local chunks, logits_cache = {}, nil
    local function append(finish)
        local start = finish - (finish - (cache:length() + 1)) + 1
        return start
    end
    local cached_logits = {}
    local function decode_chunk(last)
        local start = cache:length() + 1
        local part = ids:slice(2, start, last)
        local result = sm.no_grad(function() return cached_forward(model, part, cache) end)
        local expected = uncached:slice(2, start, last)
        local error = (result - expected):abs():max():get()
        cached_logits[#cached_logits + 1] = result
        return error
    end
    local parity_error = decode_chunk(INFER_PREFILL)
    for last = INFER_PREFILL + 1, INFER_SEQUENCE do
        parity_error = math.max(parity_error, decode_chunk(last))
    end
    local cached = sm.concat(cached_logits, 2)
    -- Independent plain-Lua reference (tests/reference_gpt.lua) using model weights.
    local weights = inference_reference_weights(model)
    local labels = { tokens }
    local _, reference_logits = reference({ tokens }, labels, weights, INFER_WIDTH, INFER_HEADS)
    local actual = values(cached:contiguous():reshape({ 1, INFER_SEQUENCE, 64 }))
    local reference_error = max_abs_diff(actual, reference_logits)
    assert(cache:length() == INFER_SEQUENCE, "cache length mismatch")
    -- Timing: prefill and per-token decode with warmup and synchronization.
    local prefill_samples, decode_samples = {}, {}
    local warmup_cache = sm.nn.KVCache({ batch = 1, heads = INFER_HEADS, capacity = INFER_CONTEXT,
        key_depth = INFER_WIDTH / INFER_HEADS, value_depth = INFER_WIDTH / INFER_HEADS, device = device })
    sm.no_grad(function()
        cached_forward(model, ids:slice(2, 1, INFER_PREFILL), warmup_cache)
        cached_forward(model, ids:slice(2, INFER_PREFILL + 1, INFER_PREFILL + 1), warmup_cache)
    end)
    for trial = 1, 5 do
        local timing_cache = sm.nn.KVCache({ batch = 1, heads = INFER_HEADS, capacity = INFER_CONTEXT,
            key_depth = INFER_WIDTH / INFER_HEADS, value_depth = INFER_WIDTH / INFER_HEADS, device = device })
        synchronize()
        local start = now()
        sm.no_grad(function() cached_forward(model, ids:slice(2, 1, INFER_PREFILL), timing_cache) end)
        synchronize()
        prefill_samples[trial] = now() - start
        local decode_total = 0
        for last = INFER_PREFILL + 1, INFER_SEQUENCE do
            synchronize()
            local token_start = now()
            sm.no_grad(function() cached_forward(model, ids:slice(2, last, last), timing_cache) end)
            synchronize()
            decode_total = decode_total + (now() - token_start)
        end
        decode_samples[trial] = decode_total / (INFER_SEQUENCE - INFER_PREFILL)
    end
    local kv_bytes = 2 * 1 * INFER_HEADS * INFER_CONTEXT * (INFER_WIDTH / INFER_HEADS) * 4
    local tolerance = device == "cuda" and 1e-4 or 2e-5
    local passed = parity_error <= tolerance and reference_error <= tolerance
    print(("PHASE0B inference_result passed=%s config=context:%d,width:%d,heads:%d,sequence:%d,prefill:%d,capacity:%d parity_max_error=%.9g reference_max_error=%.9g tolerance=%g")
        :format(tostring(passed), INFER_CONTEXT, INFER_WIDTH, INFER_HEADS, INFER_SEQUENCE, INFER_PREFILL,
            INFER_CONTEXT, parity_error, reference_error, tolerance))
    print(("PHASE0B inference_timing_median_ms prefill=%.4f decode_per_token=%.4f prefill_range=%.4f..%.4f decode_range=%.4f..%.4f prefill_tokens_per_sec=%.2f decode_tokens_per_sec=%.2f")
        :format(median(prefill_samples), median(decode_samples), math.min(unpack(prefill_samples)),
            math.max(unpack(prefill_samples)), math.min(unpack(decode_samples)), math.max(unpack(decode_samples)),
            INFER_PREFILL / (median(prefill_samples) / 1000),
            1 / (median(decode_samples) / 1000)))
    print(("PHASE0B inference_memory kv_cache_bytes=%d %s"):format(kv_bytes, memory_summary()))
    assert(passed, "KV-cache inference parity exceeded tolerance")
    return true
end

local function run_micro()
    local shape = { 64, 64 }
    local fill = {}
    for index = 1, 64 * 64 do fill[index] = ((index % 17) - 8) / 8 end
    local a = sm.tensor(fill, shape, { device = device })
    local b = sm.tensor(fill, shape, { device = device })
    local m = a:matmul(b)
    local function measure(fn, repeats)
        fn(); synchronize()
        local samples = {}
        for trial = 1, 5 do
            synchronize(); local start = now()
            for _ = 1, repeats do fn() end
            synchronize(); samples[trial] = (now() - start) / repeats
        end
        return median(samples)
    end
    local add_ms = measure(function() return a + b end, 50)
    local matmul_ms = measure(function() return a:matmul(b) end, 20)
    local sum_ms = measure(function() return m:sum(2) end, 50)
    print(("PHASE0B micro_result device=%s shape=%dx%d dtype=float32 add_ms=%.4f matmul_ms=%.4f sum_axis2_ms=%.4f %s")
        :format(device, shape[1], shape[2], add_ms, matmul_ms, sum_ms, memory_summary()))
end

if mode == "__resume_child" then
    train_worker(arg[3], arg[4], arg[5], arg[6])
    return
end
if mode == "train" then run_train() return end
if mode == "resume" then run_resume() return end
if mode == "inference" then run_inference() return end
if mode == "micro" then run_micro() return end
assert(mode == "all", "unknown benchmark mode: " .. tostring(mode))
run_micro()
run_train()
run_resume()
run_inference()
