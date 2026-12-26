-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.gelu")
local cuda = require("snowmoon.backend.cuda.gelu")
local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local scale = math.sqrt(2 / math.pi)
local sqrt_two = math.sqrt(2)

local function approximate(input)
    local inner = scale * input * (1 + 0.044715 * input * input)
    return 0.5 * input * (1 + inner:tanh())
end

local function exact(input)
    return input * (0.5 + 0.5 * (input / sqrt_two):erf())
end

registry.define{
    name = "gelu_tanh_cpu", arity = 1, internal = true,
    bfloat16 = true, mixed_dtypes = true,
    shape = function(inputs) return { shape = inputs[1].shape } end,
    forward = { cpu = cpu.forward },
    save_inputs = { 1 },
    backward = function(gradient, node)
        local value = gradient
        if tensor.state(value).buffer.dtype ~= "float32" then value = value:cast("float32") end
        if not layout.is_contiguous(tensor.state(value)) then value = value:to(value:device()) end
        local result = tensor.empty(node.plan.shape, "cpu", "float32")
        cpu.backward(tensor.state(result), node.plan, tensor.state(value), tensor.state(node.arguments[1]))
        return result
    end,
}

registry.define{
    name = "gelu_tanh", arity = 1, internal = true, save_inputs = { 1 },
    bfloat16 = true,
    shape = function(inputs) return { shape = inputs[1].shape } end,
    forward = { cuda = cuda.forward_tanh },
    backward = function(gradient, node)
        local input = node.arguments[1]
        local gradient_state = tensor.state(gradient)
        if layout.is_contiguous(gradient_state) and layout.is_contiguous(tensor.state(input)) then
            local result = tensor.empty(node.plan.shape, "cuda", "float32")
            cuda.backward_tanh(tensor.state(result), tensor.state(input), gradient_state)
            return result
        end
        if input:dtype() == "bfloat16" then input = input:cast("float32") end
        local inner = scale * input * (1 + 0.044715 * input * input)
        local tanh = inner:tanh()
        local slope = 0.5 * (1 + tanh) + 0.5 * input * (1 - tanh * tanh) * scale
            * (1 + 3 * 0.044715 * input * input)
        return gradient * slope
    end,
}

registry.define{
    name = "gelu_exact", arity = 1, internal = true, save_inputs = { 1 }, bfloat16 = true,
    autocast_output = function() return true end,
    shape = function(inputs) return { shape = inputs[1].shape } end,
    forward = { cuda = cuda.forward },
    backward = function(gradient, node)
        local input = node.arguments[1]
        local gradient_state = tensor.state(gradient)
        if layout.is_contiguous(gradient_state) then
            local result = tensor.empty(node.plan.shape, "cuda", "float32")
            cuda.backward(tensor.state(result), tensor.state(input), gradient_state)
            return result
        end
        if input:dtype() == "bfloat16" then input = input:cast("float32") end
        local z = input / sqrt_two
        local direct = gradient * (0.5 + 0.5 * z:erf())
        local through_erf = (gradient * input) * 0.5 * (2 / math.sqrt(math.pi))
        return direct + through_erf * (-(z * z)):exp() / sqrt_two
    end,
}

local function gelu_values(input, approximation)
    local state = tensor.state(input)
    if state and state.buffer.dtype == "bfloat16" then
        local native = state.buffer.device == "cuda"
            and precision.get("activations") == "bfloat16"
            and state.count > 0 and layout.is_contiguous(state)
            and not capture.current() and not registry.higher_order()
            and not registry.forward_active()
        local native_cpu = state.buffer.device == "cpu"
            and (approximation == nil or approximation == "tanh")
            and state.count > 0 and layout.is_contiguous(state)
            and not capture.current() and not replay.current() and not registry.higher_order()
            and not registry.forward_active()
        if not native and not native_cpu then
            return gelu_values(input:cast("float32"), approximation):cast("bfloat16")
        end
    end
    if approximation == nil or approximation == "tanh" then
        if state and state.buffer.device == "cpu"
            and (state.buffer.dtype == "float32" or state.buffer.dtype == "bfloat16")
            and state.count > 0 and layout.is_contiguous(state)
            and not capture.current() and not registry.higher_order()
            and not registry.forward_active() then
            return registry.call("gelu_tanh_cpu", input)
        end
        local native_dtype = state and (state.buffer.dtype == "float32"
            or (state.buffer.dtype == "bfloat16" and precision.get("activations") == "bfloat16"))
        if native_dtype and state.buffer.device == "cuda"
            and state.count > 0 and layout.is_contiguous(state)
            and not capture.current() and not registry.higher_order() and not registry.forward_active() then
            return registry.call("gelu_tanh", input)
        end
        return approximate(input)
    end
    assert(approximation == "none", "GELU approximation must be 'tanh' or 'none'")
    local state = tensor.state(input)
    local native_dtype = state and (state.buffer.dtype == "float32"
        or (state.buffer.dtype == "bfloat16" and precision.get("activations") == "bfloat16"))
    if native_dtype and state.buffer.device == "cuda" and state.count > 0 and layout.is_contiguous(state)
        and not capture.current() and not registry.higher_order() then
        return registry.call("gelu_exact", input)
    end
    return exact(input)
end

local function gelu(input, approximation)
    local output = gelu_values(input, approximation)
    local state = tensor.state(input)
    if state and state.buffer.dtype == "float32" then
        local storage = precision.activation_storage(state.buffer.device, "float32",
            capture.current() ~= nil or replay.current() ~= nil
            or registry.higher_order() or registry.forward_active())
        if storage then return output:cast(storage) end
    end
    return output
end

return gelu
