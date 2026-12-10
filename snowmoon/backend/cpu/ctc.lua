local ffi = require("ffi")
local memory = require("snowmoon.core.memory")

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

local function forward(input, batch, frames, classes, labels, skip)
    local states = #labels
    local probabilities = log_probabilities(input, batch, frames, classes)
    local alpha = scratch(frames * states)
    for state = 1, states do
        alpha[state - 1] = state <= 2 and probabilities[labels[state]] or negative_infinity
    end
    for frame = 1, frames - 1 do
        local current, previous = frame * states, (frame - 1) * states
        for state = 1, states do
            local path = alpha[previous + state - 1]
            if state > 1 then path = log_add(path, alpha[previous + state - 2]) end
            if skip[state] then path = log_add(path, alpha[previous + state - 3]) end
            alpha[current + state - 1] = path + probabilities[frame * classes + labels[state]]
        end
    end
    local final = frames * states - 1
    local likelihood = alpha[final]
    if states > 1 then likelihood = log_add(likelihood, alpha[final - 1]) end
    assert(likelihood > negative_infinity, "CTC has no finite alignment")
    return likelihood, probabilities, alpha
end

function ctc.forward(output, plan, inputs)
    local loss = 0
    for batch, frames in ipairs(plan.frames) do
        if frames > 0 then
            local labels = plan.labels[batch]
            local likelihood = forward(inputs[1], batch, frames, plan.classes, labels, plan.skip[batch])
            loss = loss - likelihood * plan.scales[batch]
        end
    end
    output.buffer.data[0] = loss
end

function ctc.gradient(output, plan, input, upstream)
    local target, classes = output.buffer.data, plan.classes
    for batch, frames in ipairs(plan.frames) do
        if frames > 0 then
            local labels, skip = plan.labels[batch], plan.skip[batch]
            local states, scale = #labels, upstream * plan.scales[batch]
            local likelihood, probabilities, alpha = forward(input, batch, frames, classes, labels, skip)
            local later, earlier, posterior = scratch(states), scratch(states), scratch(classes)
            for state = 1, states do
                later[state - 1] = state >= states - 1 and 0 or negative_infinity
            end
            for frame = frames - 1, 0, -1 do
                local time, start = frame * classes, frame * states
                for class = 0, classes - 1 do posterior[class] = 0 end
                for state = 1, states do
                    local class = labels[state]
                    posterior[class] = posterior[class] + exp(alpha[start + state - 1] + later[state - 1] - likelihood)
                end
                local offset = ((batch - 1) * plan.time + frame) * classes
                for class = 0, classes - 1 do
                    target[offset + class] = scale * (exp(probabilities[time + class]) - posterior[class])
                end
                if frame > 0 then
                    for state = 1, states do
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
    end
end

return ctc
