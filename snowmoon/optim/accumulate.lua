-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local backward = require("snowmoon.autograd.backward")
local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local function finite(value)
    return value > -math.huge and value < math.huge
end

local function scalar(value, device, name)
    local state = tensor.state(value)
    assert(state and #state.shape == 0 and state.buffer.dtype == "float32" and state.buffer.device == device,
        name .. " must be an FP32 scalar tensor on the parameter device")
end

local function weight_value(weight, device)
    if type(weight) == "number" then
        assert(weight >= 0 and finite(weight), "loss weight must be finite and non-negative")
        return weight
    end
    scalar(weight, device, "loss weight")
    assert(not tape.requires_grad(weight), "loss weight must be independent of gradients")
    return weight
end

local function add_microbatch(state, objective, batch)
    local numerator, weight = objective(batch)
    scalar(numerator, state.device, "loss sum")
    weight = weight_value(weight, state.device)
    local graph = tape.graph()
    local tracked = tape.tracked_in(graph, numerator)
    tape.no_grad(function()
        local parts = tracked and backward.run(graph, numerator) or {}
        for index, parameter in ipairs(state.parameters) do
            local gradient = parts[parameter]
            if gradient then
                local previous = state.gradients[index]
                state.gradients[index] = previous and previous + gradient or gradient * 1
            end
        end
        local part = numerator:detach()
        state.total = (state.total or 0) + part
        if type(weight) == "number" then
            state.numeric_weight = state.numeric_weight + weight
        else
            -- Propagate invalid weights to the final check without a readback per batch.
            local valid = registry.call("le", 0, weight)
            local checked = registry.call("where", valid, weight, math.huge)
            state.tensor_weight = state.tensor_weight and state.tensor_weight + checked or checked
        end
    end)
end

return function(parameters, batches, objective)
    capture.require_eager("accumulating gradients")
    replay.reject("accumulating gradients")
    assert(tape.recording() and not tape.graph().functional, "gradient accumulation requires an eager training graph")
    assert(type(batches) == "function" and type(objective) == "function",
        "gradient accumulation expects a batch iterator and an objective function")
    local label = "gradient accumulation parameters"
    assert(layout.dense_length(parameters, label, tensor.state) > 0, label .. " must be nonempty")
    parameters = layout.copy(parameters)
    local device, seen = nil, {}
    for _, parameter in ipairs(parameters) do
        local input = tensor.state(parameter)
        assert((input.buffer.dtype == "float32" or input.buffer.dtype == "bfloat16")
            and not tape.node(tape.graph(), parameter),
            "gradient accumulation expects float32/bfloat16 leaf parameters")
        assert(not device or input.buffer.device == device, "gradient accumulation requires one parameter device")
        assert(not seen[parameter], "gradient accumulation parameters must be unique")
        device, seen[parameter] = input.buffer.device, true
    end

    local state = { parameters = parameters, device = device, gradients = {}, numeric_weight = 0 }
    for batch in batches do
        tape.single_use(parameters, add_microbatch, state, objective, batch)
    end

    local total_weight = state.numeric_weight + (state.tensor_weight and state.tensor_weight:get() or 0)
    assert(total_weight >= 0 and finite(total_weight), "total loss weight must be finite and non-negative")
    local total_loss = state.total and state.total:get() or 0
    assert(finite(total_loss), "loss sum must be finite")
    if total_weight == 0 then
        assert(total_loss == 0, "zero loss weight requires a zero loss sum")
        return 0, nil, 0
    end
    local device_weight = dtype.scalar(total_weight)
    assert(device_weight > 0 and finite(device_weight), "total loss weight must be representable in FP32")

    local gradients = tape.no_grad(function()
        local result = {}
        for index = 1, #parameters do
            local gradient = state.gradients[index]
            result[index] = gradient and gradient / device_weight or false
        end
        return result
    end)
    return total_loss / total_weight, gradients, total_weight
end
