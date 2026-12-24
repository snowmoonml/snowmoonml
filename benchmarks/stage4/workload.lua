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

local function train_worker(kind, input_path, output_path, result_path)
    local data, model, parameters, optimizer = new_training_model_optimizer()
    local completed = 0
    if kind == "resume" then completed = training_checkpoint.load(input_path, parameters, optimizer) end
    local first = completed + 1
    local last = kind == "part1" and TRAIN_HALF or TRAIN_STEPS
    local batch = data:batches("train", TRAIN_BATCH, TRAIN_CONTEXT, TRAIN_DATA_SEED, device, completed)
    local losses = {}
    for _ = first, last do
        local inputs, targets = batch()
        optimizer:zero_grad()
        local objective = loss_for(model, data, inputs, targets)
        local value = objective:get()
        assert(value == value and value < math.huge, "training loss became non-finite")
        objective:backward()
        optimizer:step()
        losses[#losses + 1] = value
    end
    local final_validation = validation_loss(model, data)
    training_checkpoint.save(output_path, parameters, optimizer, last)
    local out = assert(io.open(result_path, "w"))
    out:write(("step=%d\nloss=%.9g\nvalidation=%.9g\n")
        :format(last, losses[#losses] or 0, final_validation))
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
    local loss_error = math.abs((result_a.loss or 0) - (result_b.loss or 0))
    local validation_error = math.abs((result_a.validation or 0) - (result_b.validation or 0))
    local tolerance = device == "cuda" and 5e-5 or 2e-6
    local passed = step_a == TRAIN_STEPS and parameter_error <= tolerance
        and optimizer_error <= tolerance and loss_error <= tolerance and validation_error <= tolerance
    print(("STAGE4 resume_result passed=%s steps=%d fresh_process_workers=3 parameter_max_error=%.9g optimizer_max_error=%.9g loss_error=%.9g validation_error=%.9g tolerance=%g")
        :format(tostring(passed), step_a, parameter_error, optimizer_error, loss_error, validation_error, tolerance))
    os.remove(final_uninterrupted); os.remove(mid); os.remove(final_resumed)
    os.remove(result_uninterrupted); os.remove(result_resumed)
    os.remove(prefix .. ".part1.result")
    assert(passed, "checkpoint resume parity exceeded tolerance")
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
    print(("STAGE4 train device=%s dtype=float32 config=context:%d,width:%d,heads:%d,batch:%d,steps:%d,lr:%g,seed:%d corpus_bytes:%d vocabulary:%d")
        :format(device, TRAIN_CONTEXT, TRAIN_WIDTH, TRAIN_HEADS, TRAIN_BATCH, TRAIN_STEPS, TRAIN_LR,
            TRAIN_DATA_SEED, data.training_bytes + data.validation_bytes, data.vocabulary))
    print(("STAGE4 train_result passed_loss_decrease=%s validation_initial=%.6f validation_final=%.6f train_initial_avg=%.6f train_final_avg=%.6f")
        :format(tostring(passed), initial_loss, final_loss, initial_train_avg, final_train_avg))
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
    print(("STAGE4 inference_result passed=%s config=batch:2,context:%d,width:%d,heads:%d,sequence:%d,prefill:%d,capacity:%d parity_max_error=%.9g reference_max_error=%.9g reset_max_error=%.9g masked_parity_error=%.9g" ..
        " masked_prefix_error=%.9g tolerance=%g")
        :format(tostring(passed), INFER_CONTEXT, INFER_WIDTH, INFER_HEADS, INFER_SEQUENCE, INFER_PREFILL,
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
    train_worker(arg[3], arg[4], arg[5], arg[6])
    return
end
if mode == "train" then run_train() return end
if mode == "resume" then run_resume() return end
if mode == "inference" then run_inference() return end
assert(mode == "all", "unknown Stage 4 mode: " .. tostring(mode))
run_train()
run_resume()
run_inference()
