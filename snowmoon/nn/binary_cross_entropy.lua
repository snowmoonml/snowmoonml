-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.binary_cross_entropy")
local cuda = require("snowmoon.backend.cuda.binary_cross_entropy")
local broadcast = require("snowmoon.ops.broadcast")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local backends = { cpu = cpu, cuda = cuda }
local function shape(inputs)
    local scores, labels = inputs[1], inputs[2]
    assert(layout.same_shape(scores.shape, labels.shape), "binary cross-entropy targets must match logits shape")
    local strides = { scores.strides, labels.strides,
        broadcast.to(inputs[3], scores.shape), broadcast.to(inputs[4], scores.shape) }
    return { shape = scores.shape, input_strides = strides, inputs = inputs }
end

local function backward(gradient, node)
    local input = tensor.state(gradient)
    local device = input.buffer.device
    local logits = node.parents[1] and tensor.empty(input.shape, device, "float32")
    local targets = node.parents[2] and tensor.empty(input.shape, device, "float32")
    backends[device].backward(node.plan, input, tensor.state(logits), tensor.state(targets))
    return logits, targets
end

local function elementwise_derivatives(logits, targets, weight, positive)
    local x, y = logits, targets
    local neg_x = registry.call("neg", x)
    local sigmoid_x = registry.call("sigmoid", x)
    local sigmoid_neg = registry.call("sigmoid", neg_x)
    local softplus_x = registry.call("softplus", x)
    local softplus_neg = registry.call("softplus", neg_x)
    local one_minus_y = registry.call("sub", 1, y)
    local weighted_y = registry.call("mul", positive, y)
    local logit_coefficient = registry.call("mul", weight,
        registry.call("sub", registry.call("mul", one_minus_y, sigmoid_x),
            registry.call("mul", weighted_y, sigmoid_neg)))
    local target_coefficient = registry.call("mul", weight,
        registry.call("sub", registry.call("mul", positive, softplus_neg), softplus_x))
    return logit_coefficient, target_coefficient
end

local function jvp(tangents, output, _, logits, targets, weight, positive)
    local dx, dy, dw, dp = tangents[1], tangents[2], tangents[3], tangents[4]
    if not (dx or dy or dw or dp) then
        return tensor.full_like(output, 0, "float32")
    end
    local result
    local function add(value)
        result = result and registry.call("add", result, value) or value
    end
    if dx or dy then
        local logit_coefficient, target_coefficient =
            elementwise_derivatives(logits, targets, weight, positive)
        if dx then add(registry.call("mul", dx, logit_coefficient)) end
        if dy then add(registry.call("mul", dy, target_coefficient)) end
    end
    if dw or dp then
        local neg_x = registry.call("neg", logits)
        local softplus_x = registry.call("softplus", logits)
        local softplus_neg = registry.call("softplus", neg_x)
        local one_minus_y = registry.call("sub", 1, targets)
        if dw then
            local base = registry.call("add",
                registry.call("mul", one_minus_y, softplus_x),
                registry.call("mul", registry.call("mul", positive, targets), softplus_neg))
            add(registry.call("mul", dw, base))
        end
        if dp then
            local derivative = registry.call("mul", weight,
                registry.call("mul", targets, softplus_neg))
            add(registry.call("mul", dp, derivative))
        end
    end
    return result
end

local function higher_order(gradient, node)
    local logits, targets, weight, positive = unpack(node.arguments)
    local logit_coefficient, target_coefficient =
        elementwise_derivatives(logits, targets, weight, positive)
    return registry.call("mul", gradient, logit_coefficient),
        node.parents[2] and registry.call("mul", gradient, target_coefficient) or nil,
        nil, nil
end

registry.define{
    name = "binary_cross_entropy_elements", arity = 4, internal = true, scalars = true,
    shape = shape, forward = { cpu = cpu.forward, cuda = cuda.forward }, backward = backward,
    jvp = jvp, higher_order = higher_order,
    save_inputs = function(parents)
        -- Also enforce this when sm.jit replays with a tracked weight input.
        assert(not parents[3] and not parents[4], "binary cross-entropy weights must not require gradients")
        return { 1, 2, 3, 4 }
    end,
}

local function float32(value, name)
    local state = tensor.state(value)
    assert(state and (state.buffer.dtype == "float32" or state.buffer.dtype == "float64"
        or state.buffer.dtype == "bfloat16"),
        "binary cross-entropy " .. name .. " must be a float32, float64, or bfloat16 tensor")
    return state.buffer.dtype == "bfloat16" and value:cast("float32") or value
end

local function weight_argument(value, name)
    if value == nil then return 1 end
    if type(value) == "number" then
        assert(value >= 0 and dtype.scalar(value) < math.huge, name .. " must be finite and non-negative")
        return value
    end
    assert(not tape.recording() or not tape.tracked_in(tape.graph(), value),
        "binary cross-entropy weights must not require gradients")
    return float32(value, name)
end

return function(logits, targets, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "expected binary cross-entropy options table")
    for key in pairs(options) do
        assert(key == "reduction" or key == "weight" or key == "pos_weight",
            "unknown binary cross-entropy option: " .. tostring(key))
    end
    local reduction = options.reduction
    if reduction == nil then reduction = "mean" end
    assert(reduction == "none" or reduction == "sum" or reduction == "mean",
        "binary cross-entropy reduction must be 'none', 'sum', or 'mean'")

    local wide_logits, wide_targets = float32(logits, "logits"), float32(targets, "targets")
    local weight, positive = weight_argument(options.weight, "weight"), weight_argument(options.pos_weight, "pos_weight")
    local losses
    local logits_state, targets_state = tensor.state(logits), tensor.state(targets)
    if logits_state.buffer.dtype == "float64" or targets_state.buffer.dtype == "float64" then
        assert(logits_state.buffer.dtype == "float64" and targets_state.buffer.dtype == "float64",
            "binary cross-entropy float64 tensors must share dtype")
        if type(weight) == "table" and tensor.state(weight) then
            assert(tensor.state(weight).buffer.dtype == "float64", "binary cross-entropy weight must be float64")
        end
        if type(positive) == "table" and tensor.state(positive) then
            assert(tensor.state(positive).buffer.dtype == "float64", "binary cross-entropy pos_weight must be float64")
        end
        local negative_term = registry.call("mul", weight,
            registry.call("mul", registry.call("sub", 1, wide_targets), registry.call("softplus", wide_logits)))
        local positive_term = registry.call("mul", weight,
            registry.call("mul", registry.call("mul", positive, wide_targets),
                registry.call("softplus", registry.call("neg", wide_logits))))
        losses = registry.call("add", negative_term, positive_term)
    else
        losses = registry.call("binary_cross_entropy_elements", wide_logits,
            wide_targets, weight, positive)
    end
    if reduction == "none" then return losses end
    if reduction == "sum" then return losses:sum() end
    return losses:mean()
end
