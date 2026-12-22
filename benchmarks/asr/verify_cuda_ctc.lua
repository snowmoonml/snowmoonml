-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local draw = require("snowmoon.core.random")(2307)
local check = require("tests.check")
assert(os.getenv("SNOWMOON_CTC_CUDA") == "1", "enable device alignment with SNOWMOON_CTC_CUDA=1")

local function integer(low, high) return low + math.floor(draw() * (high - low + 1)) end
local maximum_loss, maximum_gradient = 0, 0
for trial = 1, 128 do
    local batch, time, classes = integer(1, 4), integer(0, 48), integer(2, 9)
    local values, targets, lengths, blank = {}, {}, {}, integer(1, classes)
    for i = 1, batch * time * classes do values[i] = (draw() - 0.5) * (trial % 4 == 0 and 160 or 14) end
    for row = 1, batch do
        local target, length = {}, integer(0, time)
        local minimum = 0
        for i = 1, integer(0, length) do
            local token = integer(1, classes - 1)
            if token >= blank then token = token + 1 end
            minimum = minimum + (token == target[i - 1] and 2 or 1)
            if minimum > length then break end
            target[i] = token
        end
        targets[row], lengths[row] = target, length
    end
    local shape = trial % 2 == 0 and { batch, classes, time } or { batch, time, classes }
    local cpu = sm.tensor(values, shape)
    local gpu = cpu:to("cuda")
    if trial % 2 == 0 then cpu, gpu = cpu:transpose(2, 3), gpu:transpose(2, 3) end
    cpu:requires_grad_()
    gpu:requires_grad_()
    local expected = sm.nn.ctc_loss(cpu, targets, lengths, blank)
    local actual = sm.nn.ctc_loss(gpu, targets, lengths, blank)
    assert(actual:device() == "cuda")
    local difference = math.abs(actual:get() - expected:get())
    maximum_loss = math.max(maximum_loss, difference)
    assert(difference <= 1e-6, "loss error at case " .. trial)
    for _, seed in ipairs({ 1.31, -2.5 }) do
        cpu:zero_grad()
        gpu:zero_grad()
        local x, y = expected * seed, actual * seed
        x:backward()
        y:backward()
        if cpu:numel() > 0 then
            local error = (cpu.grad - gpu.grad:to("cpu")):abs():max():get()
            maximum_gradient = math.max(maximum_gradient, error)
            assert(error <= 1e-7, "gradient error at case " .. trial)
        end
    end
    assert(sm.no_grad(sm.nn.ctc_loss, gpu, targets, lengths, blank):get() == actual:get(), "evaluation disagrees")
end

local invalid = sm.tensor({ 0, math.huge, 0, 0 }, { 1, 2, 2 }, { device = "cuda" })
check.fails("NaN or positive infinity", function() sm.nn.ctc_loss(invalid, { { 2 } }) end)
local impossible = sm.tensor({ -math.huge, 0, -math.huge, 0, -math.huge, 0 }, { 1, 3, 2 }, { device = "cuda" })
check.fails("no finite alignment", function() sm.nn.ctc_loss(impossible, { { 2, 2 } }) end)
local empty_frame = sm.tensor({ -math.huge, -math.huge }, { 1, 1, 2 }, { device = "cuda" })
check.fails("no finite logits", function() sm.nn.ctc_loss(empty_frame, { { 2 } }) end)
print(("PASS 128 CUDA CTC cases and two seeds each | maximum loss error %.8g | maximum gradient error %.8g")
    :format(maximum_loss, maximum_gradient))
