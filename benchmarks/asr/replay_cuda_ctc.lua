-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local acoustic_model = require("examples.asr.asr_model")
local checkpoint = require("examples.asr.asr_checkpoint")
local metrics = require("examples.asr.metrics")
local speech = require("examples.asr.librispeech_data")
local milliseconds = require("benchmarks.clock")
local runtime = require("snowmoon.backend.cuda.runtime").load()

assert(os.getenv("SNOWMOON_CTC_CUDA") == "1" and os.getenv("SNOWMOON_CTC_LIB")
    and tonumber(os.getenv("SNOWMOON_CTC_THREADS")) == 4, "enable CUDA CTC and the four-worker host aligner")
local directory, destination = assert(arg[1]), assert(arg[2])
local steps, batch_size, interval = 32, 8, 8
local training = speech.open(directory .. "/train.cache", "cuda")
local validation = speech.open(directory .. "/dev.cache", "cuda")
for speaker in pairs(validation.speakers) do
    assert(not training.speakers[speaker], "training and validation speakers overlap")
end

local function host_loss(logits, targets, lengths)
    return sm.nn.ctc_loss(logits:to("cpu"), targets, lengths, speech.blank):to("cuda")
end

local function device_loss(logits, targets, lengths)
    return sm.nn.ctc_loss(logits, targets, lengths, speech.blank)
end

local function load(loss)
    local model = acoustic_model(speech.bands, speech.classes, "cuda")
    local parameters = model:parameters()
    local optimizer = sm.optim.AdamW(parameters, { lr = 0.001 })
    local start = checkpoint.load(directory .. "/initial.chk", parameters, optimizer)
    return { model = model, optimizer = optimizer, parameters = parameters, start = start, loss = loss }
end

local host, device = load(host_loss), load(device_loss)
assert(host.start == device.start and host.start > 0, "expected a trained checkpoint")

local function synchronize()
    runtime.check(runtime.cudart.cudaDeviceSynchronize(), "speech replay synchronization")
end

local function update(run, features, targets, lengths)
    synchronize()
    local start = milliseconds()
    run.optimizer:zero_grad()
    local logits, encoded = run.model(features, lengths)
    local loss = run.loss(logits, targets, encoded)
    local value = loss:get()
    loss:backward()
    run.optimizer:step()
    synchronize()
    assert(value >= 0 and value < math.huge, "non-finite training loss")
    return value, milliseconds() - start
end

local function difference(a, b)
    local error = (a - b):abs():max():get()
    assert(error >= 0 and error < math.huge, "non-finite tensor difference")
    return error
end

local function compare_state(step)
    local parameters, gradients, first, second = 0, 0, 0, 0
    local left, right = host.optimizer:state_dict().states, device.optimizer:state_dict().states
    for i, weight in ipairs(host.parameters) do
        parameters = math.max(parameters, difference(weight, device.parameters[i]))
        if step > host.start then gradients = math.max(gradients, difference(weight.grad, device.parameters[i].grad)) end
        assert(left[i].step == step and right[i].step == step, "optimizer step changed")
        first = math.max(first, difference(left[i].first, right[i].first))
        second = math.max(second, difference(left[i].second, right[i].second))
    end
    assert(parameters <= 2e-6 and gradients <= 2e-6 and first <= 2e-7 and second <= 2e-8,
        "training state diverged at update " .. step)
    return parameters, gradients, first, second
end

local samples = assert(io.open(destination .. "/asr-cuda-updates.tsv", "w"))
local summary = assert(io.open(destination .. "/asr-cuda-validation.tsv", "w"))
assert(samples:write("update\tutterances\tencoded_frames\thost_ms\tcuda_ms\thost_loss\tcuda_loss\n"))
assert(summary:write("update\thost_loss\tcuda_loss\tcer\twer\tlogit_error\tparameter_error\tgradient_error\tfirst_error\tsecond_error\n"))

local function validate(step)
    local gold, actual = metrics.new(), metrics.new()
    local host_total, device_total, logits_error = 0, 0, 0
    for features, targets, lengths, records in validation.batches(batch_size) do
        local a, left_lengths = host.model(features, lengths)
        local b, right_lengths = device.model(features, lengths)
        local predictions = {}
        host_total = host_total + #records * host.loss(a, targets, left_lengths):get()
        device_total = device_total + #records * device.loss(b, targets, right_lengths):get()
        logits_error = math.max(logits_error, difference(a, b))
        metrics.add(gold, a, left_lengths, targets, records, nil, function(_, index, _, text, blank_frames, frames)
            predictions[index] = { text, blank_frames, frames }
        end)
        metrics.add(actual, b, right_lengths, targets, records, nil, function(_, index, record, text, blank_frames, frames)
            local expected = predictions[index]
            assert(expected[1] == text and expected[2] == blank_frames and expected[3] == frames,
                "validation transcript or frame counts changed for " .. record.id)
        end)
    end
    assert(gold.utterances == validation.count and actual.utterances == validation.count)
    local a, b = host_total / gold.utterances, device_total / actual.utterances
    assert(math.abs(a - b) <= 2e-5 and logits_error <= 2e-4, "validation diverged at update " .. step)
    local parameters, gradients, first, second = compare_state(step)
    local cer, wer = 100 * gold.char_errors / gold.characters, 100 * gold.word_errors / gold.words
    assert(summary:write(("%d\t%.9f\t%.9f\t%.6f\t%.6f\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\n")
        :format(step, a, b, cer, wer, logits_error, parameters, gradients, first, second)))
    assert(summary:flush())
    print(("Validation %d | %d matching transcripts | CTC %.9f / %.9f | CER %.2f%% | logits %.3g | gradients %.3g | weights %.3g | moments %.3g, %.3g")
        :format(step, gold.utterances, a, b, cer, logits_error, gradients, parameters, first, second))
end

io.stdout:setvbuf("line")
print(("Paired CUDA speech replay | %d training | %d validation | checkpoint %d | %d updates")
    :format(training.count, validation.count, host.start, steps))
sm.no_grad(validate, host.start)
local per_epoch = math.ceil(training.count / batch_size)
local epoch, skip = math.floor(host.start / per_epoch), host.start % per_epoch
local batches = training.batches(batch_size, 10214 + epoch, skip)
local maximum = 0
for offset = 1, steps do
    local features, targets, lengths = batches()
    if not features then
        epoch = epoch + 1
        batches = training.batches(batch_size, 10214 + epoch)
        features, targets, lengths = batches()
    end
    local a, b, host_ms, cuda_ms
    if offset % 2 == 0 then
        b, cuda_ms = update(device, features, targets, lengths)
        a, host_ms = update(host, features, targets, lengths)
    else
        a, host_ms = update(host, features, targets, lengths)
        b, cuda_ms = update(device, features, targets, lengths)
    end
    local step, frames = host.start + offset, 0
    for _, length in ipairs(lengths) do frames = frames + math.ceil(length / 2) end
    local delta = math.abs(a - b)
    assert(delta <= 2e-5, "training loss diverged at update " .. step)
    maximum = math.max(maximum, delta)
    assert(samples:write(("%d\t%d\t%d\t%.6f\t%.6f\t%.9f\t%.9f\n")
        :format(step, #targets, frames, host_ms, cuda_ms, a, b)))
    if offset % interval == 0 then sm.no_grad(validate, step) end
end

assert(samples:close())
assert(summary:close())
training.close()
validation.close()
print(("PASS paired CUDA CTC replay | maximum training CTC difference %.8g"):format(maximum))
local usage = sm.memory.stats()
print(("CUDA peak requested bytes %d | peak reserved bytes %d"):format(usage.peak_requested_bytes, usage.peak_reserved_bytes))
local memory_report = assert(io.open(destination .. "/asr-cuda-memory.tsv", "w"))
assert(memory_report:write("peak_requested_bytes\tpeak_reserved_bytes\n",
    ("%d\t%d\n"):format(usage.peak_requested_bytes, usage.peak_reserved_bytes)))
assert(memory_report:close())
