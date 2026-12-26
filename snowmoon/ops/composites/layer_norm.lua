-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.layer_norm")
local cuda = require("snowmoon.backend.cuda.layer_norm")
local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function define_rows(name, recompute)
    registry.define{
        name = name, arity = 1, parameters = 1, internal = true,
        shape = function(inputs, epsilon)
            local shape = inputs[1].shape
            return { shape = shape, width = shape[#shape], epsilon = epsilon, recompute = recompute }
        end,
        forward = { cuda = cuda.forward },
        save_inputs = recompute and { 1 } or nil,
        backward = function(gradient, node)
            local result = tensor.empty(node.plan.shape, "cuda", "float32")
            local original = recompute and tensor.state(node.arguments[1]) or nil
            cuda.backward(tensor.state(result), node.plan, tensor.state(gradient), original)
            return result
        end,
    }
end

define_rows("layer_norm_rows", false)
define_rows("layer_norm_recompute_rows", true)

registry.define{
    name = "layer_norm_affine_rows", arity = 3, parameters = 1, internal = true,
    shape = function(inputs, epsilon)
        local input, weight, bias = inputs[1], inputs[2], inputs[3]
        local shape = input.shape
        local width = shape[#shape]
        assert(#weight.shape == 1 and weight.shape[1] == width,
            "layer_norm_affine_rows weight shape mismatch")
        assert(#bias.shape == 1 and bias.shape[1] == width,
            "layer_norm_affine_rows bias shape mismatch")
        return { shape = shape, width = width, epsilon = epsilon }
    end,
    forward = { cuda = cuda.forward_affine },
    jvp = false,
}

registry.define{
    name = "layer_norm_affine_cuda_rows", arity = 3, parameters = 1, internal = true,
    shape = function(inputs, epsilon)
        local input, weight, bias = inputs[1], inputs[2], inputs[3]
        local shape = input.shape
        local width = shape[#shape]
        assert(#weight.shape == 1 and weight.shape[1] == width,
            "layer_norm_affine_cuda_rows weight shape mismatch")
        assert(#bias.shape == 1 and bias.shape[1] == width,
            "layer_norm_affine_cuda_rows bias shape mismatch")
        local rows = input.count / width
        return { shape = shape, width = width, epsilon = epsilon, rows = rows, count = input.count }
    end,
    forward = { cuda = cuda.forward_affine_training },
    save_inputs = { 1, 2, 3 },
    backward = function(gradient, node)
        local weight, bias = node.arguments[2], node.arguments[3]
        local gradient_state = tensor.state(gradient)
        if not layout.is_contiguous(gradient_state) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cuda", "float32")
        cuda.backward_affine_input(tensor.state(input_gradient), node.plan, tensor.state(gradient),
            tensor.state(weight))
        local weight_gradient = tensor.empty(tensor.state(weight).shape, "cuda", "float32")
        local bias_gradient = tensor.empty(tensor.state(bias).shape, "cuda", "float32")
        cuda.backward_weight(tensor.state(weight_gradient), tensor.state(bias_gradient), node.plan,
            tensor.state(gradient))
        return input_gradient, weight_gradient, bias_gradient
    end,
    jvp = false,
}

registry.define{
    name = "layer_norm_affine_cpu_rows", arity = 3, parameters = 1, internal = true,
    shape = function(inputs, epsilon)
        local input, weight, bias = inputs[1], inputs[2], inputs[3]
        local shape = input.shape
        local width = shape[#shape]
        assert(#weight.shape == 1 and weight.shape[1] == width,
            "layer_norm_affine_cpu_rows weight shape mismatch")
        assert(#bias.shape == 1 and bias.shape[1] == width,
            "layer_norm_affine_cpu_rows bias shape mismatch")
        return { shape = shape, width = width, epsilon = epsilon }
    end,
    forward = { cpu = cpu.forward_affine },
    save_inputs = { 1, 2, 3 },
    backward = function(gradient, node)
        local weight = node.arguments[2]
        local gradient_state = tensor.state(gradient)
        if not layout.is_contiguous(gradient_state) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cpu", "float32")
        cpu.backward_affine_input(tensor.state(input_gradient), node.plan, tensor.state(gradient),
            tensor.state(node.arguments[1]), tensor.state(weight))
        local weight_gradient = tensor.empty(tensor.state(weight).shape, "cpu", "float32")
        local bias_gradient = tensor.empty(tensor.state(weight).shape, "cpu", "float32")
        cpu.backward_affine_weight(tensor.state(weight_gradient), tensor.state(bias_gradient),
            node.plan, tensor.state(gradient), tensor.state(node.arguments[1]))
        return input_gradient, weight_gradient, bias_gradient
    end,
    jvp = false,
}

registry.define{
    name = "layer_norm_weighted_cuda_rows", arity = 2, parameters = 1, internal = true,
    shape = function(inputs, epsilon)
        local input, weight = inputs[1], inputs[2]
        local shape = input.shape
        local width = shape[#shape]
        assert(#weight.shape == 1 and weight.shape[1] == width,
            "layer_norm_weighted_cuda_rows weight shape mismatch")
        local rows = input.count / width
        return { shape = shape, width = width, epsilon = epsilon, rows = rows, count = input.count }
    end,
    forward = { cuda = cuda.forward_weighted_training },
    save_inputs = { 1, 2 },
    backward = function(gradient, node)
        local weight = node.arguments[2]
        local gradient_state = tensor.state(gradient)
        if not layout.is_contiguous(gradient_state) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cuda", "float32")
        cuda.backward_affine_input(tensor.state(input_gradient), node.plan, tensor.state(gradient),
            tensor.state(weight))
        local weight_gradient = tensor.empty(tensor.state(weight).shape, "cuda", "float32")
        cuda.backward_weight(tensor.state(weight_gradient), nil, node.plan, tensor.state(gradient))
        return input_gradient, weight_gradient
    end,
    jvp = false,
}

registry.define{
    name = "layer_norm_weighted_recompute_cuda_rows", arity = 2, parameters = 1, internal = true,
    shape = function(inputs, epsilon)
        local input, weight = inputs[1], inputs[2]
        local shape = input.shape
        local width = shape[#shape]
        assert(#weight.shape == 1 and weight.shape[1] == width,
            "layer_norm_weighted_recompute_cuda_rows weight shape mismatch")
        local rows = input.count / width
        return { shape = shape, width = width, epsilon = epsilon, rows = rows, count = input.count,
            recompute = true }
    end,
    forward = { cuda = cuda.forward_weighted_training },
    save_inputs = { 1, 2 },
    backward = function(gradient, node)
        local input, weight = node.arguments[1], node.arguments[2]
        local gradient_state = tensor.state(gradient)
        if not layout.is_contiguous(gradient_state) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cuda", "float32")
        cuda.backward_affine_input(tensor.state(input_gradient), node.plan, tensor.state(gradient),
            tensor.state(weight), tensor.state(input))
        local weight_gradient = tensor.empty(tensor.state(weight).shape, "cuda", "float32")
        cuda.backward_weight(tensor.state(weight_gradient), nil, node.plan, tensor.state(gradient),
            tensor.state(input))
        return input_gradient, weight_gradient
    end,
    jvp = false,
}

registry.define{
    name = "layer_norm_weighted_cpu_rows", arity = 2, parameters = 1, internal = true,
    shape = function(inputs, epsilon)
        local input, weight = inputs[1], inputs[2]
        local shape = input.shape
        local width = shape[#shape]
        assert(#weight.shape == 1 and weight.shape[1] == width,
            "layer_norm_weighted_cpu_rows weight shape mismatch")
        return { shape = shape, width = width, epsilon = epsilon }
    end,
    forward = { cpu = cpu.forward_weight },
    save_inputs = { 1, 2 },
    backward = function(gradient, node)
        local weight = node.arguments[2]
        local gradient_state = tensor.state(gradient)
        if not layout.is_contiguous(gradient_state) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cpu", "float32")
        cpu.backward_weight_input(tensor.state(input_gradient), node.plan, tensor.state(gradient),
            tensor.state(node.arguments[1]), tensor.state(weight))
        local weight_gradient = tensor.empty(tensor.state(weight).shape, "cpu", "float32")
        cpu.backward_weight_weight(tensor.state(weight_gradient), node.plan, tensor.state(gradient),
            tensor.state(node.arguments[1]))
        return input_gradient, weight_gradient
    end,
    jvp = false,
}

registry.define{
    name = "layer_norm_affine_bf16_rows", arity = 3, parameters = 1, internal = true,
    mixed_dtypes = true, bfloat16 = true,
    shape = function(inputs, epsilon)
        local input, weight, bias = inputs[1], inputs[2], inputs[3]
        local shape = input.shape
        local width = shape[#shape]
        assert(#weight.shape == 1 and weight.shape[1] == width,
            "layer_norm_affine_bf16_rows weight shape mismatch")
        assert(#bias.shape == 1 and bias.shape[1] == width,
            "layer_norm_affine_bf16_rows bias shape mismatch")
        return { shape = shape, width = width, epsilon = epsilon }
    end,
    forward = { cuda = cuda.forward_bf16 },
    jvp = false,
}

registry.define{
    name = "layer_norm_weighted_bf16_rows", arity = 2, parameters = 1, internal = true,
    mixed_dtypes = true, bfloat16 = true,
    shape = function(inputs, epsilon)
        local input, weight = inputs[1], inputs[2]
        local shape = input.shape
        local width = shape[#shape]
        assert(#weight.shape == 1 and weight.shape[1] == width,
            "layer_norm_weighted_bf16_rows weight shape mismatch")
        return { shape = shape, width = width, epsilon = epsilon }
    end,
    forward = { cuda = cuda.forward_bf16 },
    jvp = false,
}

registry.define{
    name = "layer_norm_weighted_bf16_cuda_rows", arity = 2, parameters = 1, internal = true,
    mixed_dtypes = true, bfloat16 = true,
    shape = function(inputs, epsilon)
        local input, weight = inputs[1], inputs[2]
        local shape = input.shape
        local width = shape[#shape]
        assert(#weight.shape == 1 and weight.shape[1] == width,
            "layer_norm_weighted_bf16_cuda_rows weight shape mismatch")
        local rows = input.count / width
        return { shape = shape, width = width, epsilon = epsilon, rows = rows, count = input.count }
    end,
    forward = { cuda = cuda.forward_bf16_training },
    save_inputs = { 1, 2 },
    backward = function(gradient, node)
        local weight = node.arguments[2]
        local gradient_state = tensor.state(gradient)
        if gradient_state.buffer.dtype ~= "float32" then gradient = gradient:cast("float32") end
        if not layout.is_contiguous(tensor.state(gradient)) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cuda", "float32")
        cuda.backward_bf16_input(tensor.state(input_gradient), node.plan, tensor.state(gradient),
            tensor.state(weight))
        local weight_gradient = tensor.empty(tensor.state(weight).shape, "cuda", "float32")
        cuda.backward_bf16_weight(tensor.state(weight_gradient), nil, node.plan, tensor.state(gradient))
        return input_gradient, weight_gradient
    end,
    jvp = false,
}

registry.define{
    name = "layer_norm_affine_bf16_cuda_rows", arity = 3, parameters = 1, internal = true,
    mixed_dtypes = true, bfloat16 = true,
    shape = function(inputs, epsilon)
        local input, weight, bias = inputs[1], inputs[2], inputs[3]
        local shape = input.shape
        local width = shape[#shape]
        assert(#weight.shape == 1 and weight.shape[1] == width,
            "layer_norm_affine_bf16_cuda_rows weight shape mismatch")
        assert(#bias.shape == 1 and bias.shape[1] == width,
            "layer_norm_affine_bf16_cuda_rows bias shape mismatch")
        local rows = input.count / width
        return { shape = shape, width = width, epsilon = epsilon, rows = rows, count = input.count }
    end,
    forward = { cuda = cuda.forward_bf16_training },
    save_inputs = { 1, 2, 3 },
    backward = function(gradient, node)
        local weight, bias = node.arguments[2], node.arguments[3]
        local gradient_state = tensor.state(gradient)
        if gradient_state.buffer.dtype ~= "float32" then gradient = gradient:cast("float32") end
        if not layout.is_contiguous(tensor.state(gradient)) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cuda", "float32")
        cuda.backward_bf16_input(tensor.state(input_gradient), node.plan, tensor.state(gradient),
            tensor.state(weight))
        local weight_gradient = tensor.empty(tensor.state(weight).shape, "cuda", "float32")
        local bias_gradient = tensor.empty(tensor.state(bias).shape, "cuda", "float32")
        cuda.backward_bf16_weight(tensor.state(weight_gradient), tensor.state(bias_gradient), node.plan,
            tensor.state(gradient))
        return input_gradient, weight_gradient, bias_gradient
    end,
    jvp = false,
}

registry.define{
    name = "layer_norm_cpu_rows", arity = 1, parameters = 1, internal = true,
    shape = function(inputs, epsilon)
        local shape = inputs[1].shape
        return { shape = shape, width = shape[#shape], epsilon = epsilon }
    end,
    forward = { cpu = cpu.forward },
    save_inputs = { 1 },
    backward = function(gradient, node)
        local value = gradient
        if not layout.is_contiguous(tensor.state(value)) then value = value:to(value:device()) end
        local result = tensor.empty(node.plan.shape, "cpu", "float32")
        cpu.backward(tensor.state(result), node.plan, tensor.state(value), tensor.state(node.arguments[1]))
        return result
    end,
}

return function(input, axis, width, epsilon, single_use, select_replay)
    local state = tensor.state(input)
    if state.buffer.device == "cuda" and state.buffer.dtype == "float32"
        and axis > 0 and axis <= 2 and state.count > 0 and width <= cuda.max_width
        and not capture.current() and not registry.higher_order() and layout.is_contiguous(state) then
        local recompute = width > 128 and (single_use or (select_replay and select_replay("layer_norm", state.count * 4)))
        local operation = recompute and "layer_norm_recompute_rows" or "layer_norm_rows"
        return registry.call(operation, input, epsilon)
    end
    if state.buffer.device == "cpu" and state.buffer.dtype == "float32"
        and axis == #state.shape and state.count > 0
        and not capture.current() and not registry.higher_order() and layout.is_contiguous(state) then
        return registry.call("layer_norm_cpu_rows", input, epsilon)
    end
    local centered = input - input:sum(axis, true) / width
    local variance = (centered * centered):sum(axis, true) / width
    return centered / (variance + epsilon):sqrt()
end
