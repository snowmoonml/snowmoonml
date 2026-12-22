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

registry.define{
    name = "binary_cross_entropy_elements", arity = 4, internal = true, scalars = true,
    shape = shape, forward = { cpu = cpu.forward, cuda = cuda.forward }, backward = backward,
    save_inputs = function(parents)
        -- Also enforce this when sm.jit replays with a tracked weight input.
        assert(not parents[3] and not parents[4], "binary cross-entropy weights must not require gradients")
        return { 1, 2, 3, 4 }
    end,
}

local function float32(value, name)
    local state = tensor.state(value)
    assert(state and (state.buffer.dtype == "float32" or state.buffer.dtype == "bfloat16"),
        "binary cross-entropy " .. name .. " must be a float32 or bfloat16 tensor")
    return state.buffer.dtype == "float32" and value or value:cast("float32")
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

    local losses = registry.call("binary_cross_entropy_elements", float32(logits, "logits"),
        float32(targets, "targets"), weight_argument(options.weight, "weight"),
        weight_argument(options.pos_weight, "pos_weight"))
    if reduction == "none" then return losses end
    if reduction == "sum" then return losses:sum() end
    return losses:mean()
end
