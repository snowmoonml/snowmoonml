-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local milliseconds = require("benchmarks.clock")

local kernel_report = arg[3] and arg[3] ~= "" and assert(io.open(arg[3], "w"))
local phase, kernels
local registry = require("snowmoon.ops.registry")
local define = registry.define
if kernel_report then
    assert(kernel_report:write("trial\tphase\toperation\tcalls\ttotal_ms\n"))
    local function time_cpu(forward, name)
        if forward and forward.cpu then
            local kernel = forward.cpu
            forward.cpu = function(...)
                if not phase then return kernel(...) end
                local start = milliseconds()
                kernel(...)
                local elapsed = milliseconds() - start
                local key = phase .. "\t" .. name
                local row = kernels[key] or { calls = 0, time = 0 }
                row.calls, row.time = row.calls + 1, row.time + elapsed
                kernels[key] = row
            end
        end
    end
    registry.define = function(definition)
        if not definition.view then
            time_cpu(definition.forward, definition.name)
            time_cpu(definition.forward_tracked, definition.name)
        end
        return define(definition)
    end
end

local ctc = require("snowmoon.backend.cpu.ctc")
local ctc_backward
local gradient = ctc.gradient
ctc.gradient = function(...)
    local start = milliseconds()
    gradient(...)
    ctc_backward = milliseconds() - start
end

local sm = require("snowmoon")
registry.define = define
local acoustic_model = require("examples.asr.asr_model")
local checkpoint = require("examples.training_checkpoint")
local speech = require("examples.asr.librispeech_data")

local fixtures, destination, device = assert(arg[1]), assert(arg[2]), arg[4] or "cpu"
assert(device == "cpu" or device == "cuda", "expected cpu or cuda")
local cuda = device == "cuda" and require("snowmoon.backend.cuda.runtime").load()
local step_report = arg[5] and assert(io.open(arg[5], "w"))
local function synchronize()
    if cuda then cuda.check(cuda.cudart.cudaDeviceSynchronize(), "speech profiler synchronization") end
end

local dataset = speech.open(fixtures .. "/batch.cache", device)
local features, targets, lengths = dataset.batches(dataset.count)()
dataset.close()
local model = acoustic_model(speech.bands, speech.classes, device)
local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.001 })
local frames = 0
for _, length in ipairs(lengths) do frames = frames + math.ceil(length / 2) end
print(("%s frozen speech update | %d utterances | %d valid encoded frames"):format(device, #lengths, frames))

local function measure(segmented)
    checkpoint.load_grouped(fixtures .. "/initial.chk", { optimizer }, "frozen-librispeech-conv-ctc-v1", function(update)
        assert(update == 1, "expected the one-update AdamW checkpoint")
    end)
    optimizer:zero_grad()
    collectgarbage("collect")
    synchronize()
    kernels = {}
    if segmented then phase = "encoder" end

    local start = milliseconds()
    local logits, encoded = model(features, lengths)
    if segmented then synchronize() end
    local forward = milliseconds()
    if segmented then phase = "loss" end
    local loss = sm.nn.ctc_loss(logits, targets, encoded, speech.blank)
    local value = loss:get()
    if segmented then synchronize() end
    local after_loss = milliseconds()
    ctc_backward = 0
    if segmented then phase = "backward" end
    loss:backward()
    if segmented then synchronize() end
    local backward = milliseconds()
    if segmented then phase = "optimizer" end
    optimizer:step()
    synchronize()
    local done = milliseconds()
    phase = nil
    assert(value >= 0 and value < math.huge, "invalid training step")
    return forward - start, after_loss - forward, ctc_backward, backward - after_loss - ctc_backward,
        done - backward, done - start, value
end

for _ = 1, 3 do measure(false) end
local report = assert(io.open(destination, "w"))
assert(report:write("trial\tencoder_forward\tctc_forward\tctc_backward\tother_backward\tadamw\tstep\tloss\n"))
if step_report then assert(step_report:write("trial\tstep_ms\tloss\n")) end
for trial = 1, 9 do
    if step_report then
        local _, _, _, _, _, time, value = measure(false)
        assert(step_report:write(("%d\t%.6f\t%.9f\n"):format(trial, time, value)))
    end
    assert(report:write(("%d\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.9f\n"):format(trial, measure(true))))
    if kernel_report then
        local keys = {}
        for key in pairs(kernels) do keys[#keys + 1] = key end
        table.sort(keys)
        for _, key in ipairs(keys) do
            local row = kernels[key]
            assert(kernel_report:write(("%d\t%s\t%d\t%.6f\n"):format(trial, key, row.calls, row.time)))
        end
    end
end
assert(report:close())
if kernel_report then assert(kernel_report:close()) end
if step_report then assert(step_report:close()) end
if cuda then
    local stats = sm.memory.stats()
    print(("CUDA peak requested bytes %d | peak reserved bytes %d")
        :format(stats.peak_requested_bytes, stats.peak_reserved_bytes))
end
