-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local broadcast = require("snowmoon.ops.broadcast")
local cpu = require("snowmoon.backend.cpu.elementwise")
local cuda = require("snowmoon.backend.cuda.elementwise")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function silu(input)
    if input >= 0 then return input / (1 + math.exp(-input)) end
    -- Multiply by the input before the second factor to preserve the negative tail.
    local half = math.exp(input / 2)
    return (input * half) * half / (1 + half * half)
end

local function backward(gradient, input)
    if input >= 0 then
        local exponential = math.exp(-input)
        local denominator = 1 + exponential
        return gradient * ((1 + input * exponential / denominator) / denominator)
    end
    local half = math.exp(input / 2)
    local denominator = 1 + half * half
    return gradient * (((1 + input / denominator) * half) * half / denominator)
end

registry.define{
    name = "silu_backward", arity = 2, float64 = true, internal = true, shape = broadcast.shape,
    forward = { cpu = cpu.binary(backward), cuda = cuda.operation("silu_backward") },
    scalars = true, save_inputs = { 1, 2 }, higher_order = true,
    jvp = function(d, _, _, seed, input)
        local left = d[1] and registry.call("silu_backward", d[1], input)
        local right = d[2] and registry.call("sigmoid_backward", d[2] * seed, input)
            * (2 + input * (1 - 2 * input:sigmoid()))
        return left and right and left + right or left or right
    end,
    backward = function(g, node)
        local seed, input = unpack(node.arguments)
        local slope = registry.call("sigmoid_backward", 1, input)
        return node.parents[1] and g * registry.call("silu_backward", 1, input),
            node.parents[2] and g * seed * slope * (2 + input * (1 - 2 * input:sigmoid()))
    end,
}

registry.define{
    name = "swiglu", arity = 2, internal = true, save_inputs = { 1, 2 }, bfloat16 = true,
    shape = function(inputs)
        assert(layout.same_shape(inputs[1].shape, inputs[2].shape), "swiglu inputs must have matching shapes")
        return { shape = inputs[1].shape }
    end,
    forward = { cuda = cuda.swiglu_forward },
    backward = function(gradient, node)
        local gate, up = node.arguments[1], node.arguments[2]
        local gradient_state = tensor.state(gradient)
        if not layout.is_contiguous(gradient_state) then gradient = gradient:to(gradient:device()) end
        local gate_gradient = tensor.empty(node.plan.shape, "cuda", "float32")
        local up_gradient = tensor.empty(node.plan.shape, "cuda", "float32")
        cuda.swiglu_backward(tensor.state(gate_gradient), tensor.state(up_gradient),
            tensor.state(gate), tensor.state(up), tensor.state(gradient))
        return gate_gradient, up_gradient
    end,
    jvp = false,
}

local forward_cuda = cuda.operation("silu")
registry.define{
    name = "silu", arity = 1, float64 = true, bfloat16 = true, internal = true,
    shape = function(inputs)
        local plan = broadcast.shape(inputs)
        plan.contiguous = layout.is_contiguous(inputs[1])
        return plan
    end,
    autocast_output = function(plan) return plan.contiguous end,
    forward = { cpu = cpu.unary(silu), cuda = function(output, plan, inputs)
        local implementation = output.buffer.dtype == "bfloat16" and cuda.silu_bfloat16 or forward_cuda
        return implementation(output, plan, inputs)
    end },
    pointwise = silu,
    save_inputs = { 1 }, higher_order = true,
    jvp = function(d, _, _, input) return registry.call("silu_backward", d[1], input) end,
    backward = function(gradient, node)
        local input = node.arguments[1]
        if input:dtype() == "bfloat16" then
            local seed = tensor.state(gradient)
            if input:device() == "cuda" and node.plan.contiguous and seed.buffer.dtype == "float32"
                and layout.is_contiguous(seed) and not registry.higher_order() then
                local result = tensor.empty(seed.shape, "cuda", "float32")
                cuda.silu_backward_bfloat16(tensor.state(result), tensor.state(input), seed)
                return result
            end
            input = input:cast("float32")
        end
        return registry.call("silu_backward", gradient, input)
    end,
}

return function(input)
    local state = tensor.state(input)
    local format = state and state.buffer.dtype
    if format == "float16" then return registry.call("silu", input:cast("float32")) end
    assert(format == "float32" or format == "float64" or format == "bfloat16", "SiLU expects a floating-point tensor")
    if format == "bfloat16" then
        if state.buffer.device == "cuda" and precision.get("activations") == "bfloat16"
            and not registry.higher_order() and layout.is_contiguous(state) then
            return registry.call("silu", input)
        end
        local result = registry.call("silu", input:cast("float32"))
        return result:dtype() == "bfloat16" and result or result:cast("bfloat16")
    end
    return registry.call("silu", input)
end
