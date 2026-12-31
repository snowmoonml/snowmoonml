-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local random = require("snowmoon.core.random")
local reference = require("tests.reference")

local seed = 1729
local function inputs(shape, classes, device, draw)
    local data, count = {}, 1
    for _, size in ipairs(shape) do count = count * size end
    for i = 1, count do
        local value = draw()
        data[i] = classes and (math.floor(value * classes) + 1) or (2 * value - 1)
    end
    local create = classes and sm.indices or sm.tensor
    return create(data, shape, { device = device })
end

local function classification(model, features, targets)
    return model, function()
        local logits = model(features)
        return logits, sm.nn.cross_entropy(logits, targets)
    end
end

local function mnist(case, device, draw)
    local model = require("examples.mnist.mlp_model")(784, 64, 10, device)
    return classification(model, inputs({ case.batch, 784 }, nil, device, draw),
        inputs({ case.batch }, 10, device, draw))
end

local function gpt(case, device, draw)
    local vocabulary, context = 65, case.context
    local model = require("examples.tiny_gpt.shakespeare_char_model")(vocabulary,
        { context = context, width = 64, heads = 2, layers = 2, dropout = 0.2, seed = seed }, device)
    local ids, next_ids = {}, {}
    for _ = 1, case.batch do
        local token = math.floor(draw() * vocabulary) + 1
        for _ = 1, context do
            ids[#ids + 1] = token
            token = math.floor(draw() * vocabulary) + 1
            next_ids[#next_ids + 1] = token
        end
    end
    local tokens = sm.indices(ids, { case.batch, context }, { device = device })
    local targets = sm.indices(next_ids, nil, { device = device })
    local dropout = random(seed + 1)
    return model, function()
        local logits = model(tokens, dropout)
        return logits, sm.nn.cross_entropy(logits, targets)
    end
end

local function kws(case, device, draw)
    local speech = require("examples.kws.speech_commands")
    local model = require("examples.kws.kws_model")(speech.bands, #speech.classes, device)
    local audio = inputs({ case.batch, speech.frames, speech.bands }, nil, device, draw)
    return classification(model, audio, inputs({ case.batch }, #speech.classes, device, draw))
end

local function asr(case, device, draw)
    local speech = require("examples.asr.librispeech_data")
    local model = require("examples.asr.asr_model")(speech.bands, speech.classes, device)
    local lengths, targets = { 96, 81, 64, 53 }, { { 3, 8, 5, 5 }, { 6, 2, 7 }, { 7, 2, 7 }, { 3, 2, 2, 5, 9 } }
    local audio = inputs({ case.batch, lengths[1], speech.bands }, nil, device, draw)
    return model, function()
        local logits, encoded = model(audio, lengths)
        return logits, sm.nn.ctc_loss(logits, targets, encoded, speech.blank)
    end
end

local dlrm = require("benchmarks.dlrm.workload")
local function recommend(case, device, draw)
    local model = dlrm.model(device)
    local batch = dlrm.bind(dlrm.batch(case.batch, draw), case.batch, device)
    return model, function()
        local logits = model(batch)
        return logits, dlrm.loss(logits, batch.labels)
    end
end

local cases = {
    { name = "mnist", batch = 128, units = "images/s", prepare = mnist },
    { name = "gpt-64", batch = 2, context = 64, units = "tokens/s", prepare = gpt },
    { name = "gpt-256", batch = 2, context = 256, units = "tokens/s", prepare = gpt },
    { name = "kws", batch = 32, units = "clips/s", prepare = kws },
    { name = "asr", batch = 4, units = "utterances/s", prepare = asr },
    { name = "dlrm", batch = dlrm.batch_size, units = "examples/s", prepare = recommend },
}

if ... == "benchmarks.train_steps" then return cases end

if arg[1] == "--list" then
    for _, case in ipairs(cases) do print(case.name) end
    return
end

local case
for _, preset in ipairs(cases) do if preset.name == arg[1] then case = preset end end
assert(case, "unknown training workload. Use --list for available workloads")
local device, mode = arg[2], arg[3]
assert(device == "cpu" or device == "cuda", "expected cpu or cuda")
assert(mode == "check" or mode == "time", "expected check or time")

local function training(target)
    local model, forward = case.prepare(case, target, random(seed))
    local parameters = model:parameters()
    -- Small gradients near zero should contribute smoothly to the parity check.
    local optimizer = sm.optim.AdamW(parameters, { lr = 0.001, eps = 1e-4 })
    return function()
        optimizer:zero_grad()
        local logits, loss = forward()
        loss:backward()
        optimizer:step()
        return loss, logits
    end, parameters, optimizer
end

local function loss_value(loss)
    local value = loss:get()
    assert(value >= 0 and value < math.huge, "training loss is non-finite")
    return value
end

local function snapshot(target)
    local step, parameters, optimizer = training(target)
    local loss, logits = step()
    return loss_value(loss), logits, parameters, optimizer:state_dict().states
end

local function verify()
    local expected_loss, expected_logits, expected_params, expected_states = snapshot("cpu")
    local loss, logits, params, states = snapshot(device)
    local atol, rtol = device == "cuda" and 1e-5 or 0, device == "cuda" and 1e-5 or 0

    local function delta(label, expected, actual, absolute)
        local difference = math.abs(actual - expected)
        assert(difference <= absolute + rtol * math.abs(expected),
            ("%s: expected %.9g, got %.9g (absolute delta %.3g)"):format(label, expected, actual, difference))
        return difference
    end

    local function compare(label, expected, actual, absolute)
        assert(table.concat(expected:shape(), ",") == table.concat(actual:shape(), ","), label .. " shape mismatch")
        local lhs, rhs = reference.values(expected:to("cpu")), reference.values(actual:to("cpu"))
        local maximum = 0
        for i, value in ipairs(lhs) do
            local difference = math.abs(rhs[i] - value)
            if not (difference <= absolute + rtol * math.abs(value)) then
                delta(label .. " element " .. i, value, rhs[i], absolute)
            end
            maximum = math.max(maximum, difference)
        end
        return maximum
    end

    local loss_error = delta("loss", expected_loss, loss, atol)
    local logit_error = compare("logits", expected_logits, logits, atol)
    local gradient_error, param_error, moment_error = 0, 0, 0
    assert(#expected_params == #params and #states == #params and #expected_states == #params)
    for i, parameter in ipairs(params) do
        local expected = expected_params[i]
        gradient_error = math.max(gradient_error, compare("gradient " .. i, expected.grad, parameter.grad, atol))
        param_error = math.max(param_error, compare("updated parameter " .. i, expected, parameter, atol))
        assert(states[i].step == 1 and expected_states[i].step == 1, "unexpected AdamW step")
        moment_error = math.max(moment_error,
            compare("AdamW first moment " .. i, expected_states[i].first, states[i].first, atol * 0.1),
            compare("AdamW second moment " .. i, expected_states[i].second, states[i].second, atol * 0.001))
    end
    print(("PASS %s | %s vs CPU | loss %.8g | max abs logits %.3g loss %.3g gradients %.3g weights %.3g moments %.3g")
        :format(case.name, device, loss, logit_error, loss_error, gradient_error, param_error, moment_error))
end

local function measure(runtime, api)
    local now = require("benchmarks.clock")
    local step = training(device)
    local function sync()
        if api then api.check(api.cudart.cudaDeviceSynchronize(), "synchronize training benchmark") end
    end
    for _ = 1, 3 do loss_value(step()) end
    local samples, final_loss = {}, nil
    local repeats = api and 16 or 1
    for i = 1, 7 do
        sync()
        local start = now()
        local loss
        for _ = 1, repeats do loss = step() end
        sync()
        samples[i] = (now() - start) / repeats
        final_loss = loss_value(loss)
    end
    table.sort(samples)
    local median = samples[4]
    local memory = ""
    if api then
        local stats = sm.memory.stats()
        local info = runtime.describe(api)
        memory = (" | %s SM %s CUDA %s NVRTC %s | peak allocated %d | peak reserved %d")
            :format(info.gpu, info.capability, info.runtime, info.nvrtc, stats.peak_allocated_bytes, stats.peak_reserved_bytes)
    end
    local batch = case.batch * (case.context or 1)
    print(("%s | %s float32 | seed %d | batch %d%s | %.3f ms/update [%.3f–%.3f] | %.1f %s | final loss %.8g%s")
        :format(case.name, device, seed, case.batch, case.context and (" context " .. case.context) or "",
            median, samples[1], samples[#samples], 1000 * batch / median, case.units, final_loss, memory))
end

local runtime = device == "cuda" and require("snowmoon.backend.cuda.runtime")
local api = runtime and runtime.load()
if case.name == "asr" then
    print(device == "cuda" and os.getenv("SNOWMOON_CTC_CUDA") == "1" and "CTC loss | CUDA" or "CTC loss | CPU")
end
if mode == "check" then verify() else measure(runtime, api) end
