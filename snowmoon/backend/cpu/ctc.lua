-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local memory = require("snowmoon.core.memory")
local native = require("snowmoon.backend.cpu.ctc_native")

local ctc = {}
local double = { bytes = ffi.sizeof("double"), pointer = ffi.typeof("double *") }
local negative_infinity = -math.huge
local exp, log = math.exp, math.log

local function scratch(count)
    return memory.allocate(count, double, "cpu")
end

local function log_add(a, b)
    if a == negative_infinity then return b end
    if b == negative_infinity then return a end
    if a < b then a, b = b, a end
    return a + log(1 + exp(b - a))
end

local function log_probabilities(input, batch, frames, classes)
    local probabilities = scratch(frames * classes)
    local data, strides = input.buffer.data, input.strides
    local offset = input.offset + (batch - 1) * strides[1]
    for frame = 0, frames - 1 do
        local source = offset + frame * strides[2]
        local output = frame * classes
        local maximum = negative_infinity
        for class = 0, classes - 1 do
            local value = data[source + class * strides[3]]
            assert(value == value and value < math.huge, "CTC logits contain NaN or positive infinity")
            maximum = math.max(maximum, value)
        end
        assert(maximum > negative_infinity, "CTC frame has no finite logits")
        local total = 0
        for class = 0, classes - 1 do
            local shift = data[source + class * strides[3]] - maximum
            probabilities[output + class] = shift
            total = total + exp(shift)
        end
        local normalizer = log(total)
        for class = 0, classes - 1 do
            probabilities[output + class] = probabilities[output + class] - normalizer
        end
    end
    return probabilities
end

local function alignment_bounds(frames, states, skip)
    local first, last = {}, {}
    -- Stay and one-state moves are always legal. The skip table decides
    -- when the boundary can move by two, including across repeated labels.
    local low, high = math.max(1, states - 1), math.min(2, states)
    for frame = 0, frames - 1 do
        first[frames - 1 - frame], last[frame] = low, high
        low = math.max(1, low - (skip[low] and 2 or 1))
        high = math.min(states, high + (skip[high + 2] and 2 or 1))
    end
    return first, last
end

local function forward(probabilities, frames, classes, labels, skip)
    local states = #labels
    local alpha = scratch(frames * states)
    local first, last = alignment_bounds(frames, states, skip)
    for index = 0, frames * states - 1 do alpha[index] = negative_infinity end
    for state = first[0], last[0] do
        alpha[state - 1] = probabilities[labels[state]]
    end
    for frame = 1, frames - 1 do
        local current, previous = frame * states, (frame - 1) * states
        for state = first[frame], last[frame] do
            local path = alpha[previous + state - 1]
            if state > 1 then path = log_add(path, alpha[previous + state - 2]) end
            if skip[state] then path = log_add(path, alpha[previous + state - 3]) end
            alpha[current + state - 1] = path + probabilities[frame * classes + labels[state]]
        end
    end
    local final = frames * states - 1
    local likelihood = alpha[final]
    if states > 1 then likelihood = log_add(likelihood, alpha[final - 1]) end
    return likelihood, alpha, first, last
end

local function differentiate(target, base, frames, classes, labels, skip, likelihood, probabilities, alpha, first, last)
    local states = #labels
    local later, earlier, posterior = scratch(states), scratch(states), scratch(classes)
    for state = 1, states do
        later[state - 1] = state >= states - 1 and 0 or negative_infinity
    end
    for frame = frames - 1, 0, -1 do
        local time, start = frame * classes, frame * states
        for class = 0, classes - 1 do posterior[class] = 0 end
        for state = first[frame], last[frame] do
            local class = labels[state]
            posterior[class] = posterior[class] + exp(alpha[start + state - 1] + later[state - 1] - likelihood)
        end
        for class = 0, classes - 1 do
            target[base + time + class] = exp(probabilities[time + class]) - posterior[class]
        end
        if frame > 0 then
            -- The previous band can read at most two states beyond either
            -- edge. Clear those slots before reading the reused buffer.
            local low, high = first[frame], last[frame]
            for index = math.max(0, low - 3), low - 2 do later[index] = negative_infinity end
            for index = high, math.min(states - 1, high + 1) do later[index] = negative_infinity end
            for state = first[frame - 1], last[frame - 1] do
                local path = later[state - 1] + probabilities[time + labels[state]]
                if state < states then
                    path = log_add(path, later[state] + probabilities[time + labels[state + 1]])
                end
                if skip[state + 2] then
                    path = log_add(path, later[state + 1] + probabilities[time + labels[state + 2]])
                end
                earlier[state - 1] = path
            end
            later, earlier = earlier, later
        end
    end
end

local function lua_align(probabilities, frames, classes, labels, skip, derivatives, offset)
    local likelihood, alpha, first, last = forward(probabilities, frames, classes, labels, skip)
    if derivatives and likelihood > negative_infinity then
        differentiate(derivatives, offset, frames, classes, labels, skip, likelihood, probabilities, alpha, first, last)
    end
    return likelihood
end

local align = native and native.align or lua_align

local function evaluate_parallel(output, plan, inputs, derivatives)
    local loss, offset, group = 0, 0, {}
    for batch, frames in ipairs(plan.frames) do
        if frames > 0 then
            group[#group + 1] = { batch = batch, offset = offset,
                probabilities = log_probabilities(inputs[1], batch, frames, plan.classes) }
            offset = offset + frames * plan.classes
            if #group == native.threads then
                loss = native.align_group(group, plan, derivatives, loss)
                group = {}
            end
        end
    end
    if #group > 0 then loss = native.align_group(group, plan, derivatives, loss) end
    output.buffer.data[0] = loss
end

local function evaluate(output, plan, inputs, derivatives)
    if native and native.threads > 1 and #plan.frames > 1 then
        return evaluate_parallel(output, plan, inputs, derivatives)
    end
    local loss, offset, classes = 0, 0, plan.classes
    for batch, frames in ipairs(plan.frames) do
        if frames > 0 then
            local labels, skip = plan.labels[batch], plan.skip[batch]
            local probabilities = log_probabilities(inputs[1], batch, frames, classes)
            local likelihood = align(probabilities, frames, classes, labels, skip, derivatives, offset)
            assert(likelihood > negative_infinity, "CTC has no finite alignment")
            loss = loss - likelihood * plan.scales[batch]
            offset = offset + frames * classes
        end
    end
    output.buffer.data[0] = loss
end

function ctc.forward(output, plan, inputs)
    evaluate(output, plan, inputs)
end

function ctc.forward_tracked(output, plan, inputs)
    local frames = 0
    for _, length in ipairs(plan.frames) do frames = frames + length end
    -- Keep one unscaled float64 derivative per valid logit. The trellises
    -- remain temporary, and backward rounds only after applying its seed.
    plan.derivatives = scratch(frames * plan.classes)
    evaluate(output, plan, inputs, plan.derivatives)
end

function ctc.gradient(output, plan, upstream)
    local target, derivatives = output.buffer.data, plan.derivatives
    local classes, offset = plan.classes, 0
    for batch, frames in ipairs(plan.frames) do
        local scale = upstream * plan.scales[batch]
        local start = (batch - 1) * plan.time * classes
        local count = frames * classes
        for index = 0, count - 1 do
            target[start + index] = scale * derivatives[offset + index]
        end
        offset = offset + count
    end
end

return ctc
