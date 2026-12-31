-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local capture = require("snowmoon.core.capture")
local registry = require("snowmoon.ops.registry")
local cpu_backend = require("snowmoon.backend.cpu.rms_norm")
local cuda_backend = require("snowmoon.backend.cuda.rms_norm")
local binding = require("snowmoon.nn.parameter_binding")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local policy = require("snowmoon.autograd.remat_policy")
local precision = require("snowmoon.core.precision")
local remat = require("snowmoon.autograd.remat")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local rms_norm = {}

registry.define{
    name = "rms_norm_bf16_round_weight", arity = 2, parameters = 1, internal = true, bfloat16 = true,
    shape = function(inputs, epsilon)
        local input = inputs[1]
        return { shape = input.shape, width = 4096, rows = input.count / 4096, epsilon = epsilon }
    end,
    forward = { cuda = cuda_backend.forward_bf16_round_weight },
}

-- Some transformer recipes scale the already-rounded BF16 activation.
function rms_norm.bf16_round_weight(input, weight, epsilon)
    local x, w = tensor.state(input), tensor.state(weight)
    if x.buffer.device == "cuda" and w.buffer.device == "cuda"
        and x.buffer.dtype == "bfloat16" and w.buffer.dtype == "bfloat16"
        and x.shape[#x.shape] == 4096 and #w.shape == 1 and w.shape[1] == 4096
        and x.count >= 4096 and x.count <= 16384 and cuda_backend.supports_bf16_round_weight()
        and layout.is_contiguous(x) and layout.is_contiguous(w)
        and precision.get("matmul") == "bfloat16" and precision.get("autocast") == "float32"
        and not precision.is_deterministic() and not capture.current() and not replay.current()
        and not tape.recording() and not registry.higher_order() and not registry.forward_active() then
        return registry.call("rms_norm_bf16_round_weight", input, weight, epsilon)
    end
end

registry.define{
    name = "rms_norm_unweighted_cuda_rows", arity = 1, parameters = 2, internal = true,
    mixed_dtypes = true, bfloat16 = true,
    shape = function(inputs, epsilon, width)
        assert(type(width) == "number" and width >= 1 and width < 2^53 and width % 1 == 0,
            "rms_norm_unweighted_cuda_rows width must be a positive integer")
        return { shape = inputs[1].shape, width = width, epsilon = epsilon, rows = inputs[1].count / width }
    end,
    forward = { cuda = cuda_backend.forward },
    forward_tracked = { cuda = cuda_backend.forward_tracked },
    save_inputs = { 1 },
    backward = function(gradient, node)
        local input = node.arguments[1]
        local gradient_state = tensor.state(gradient)
        if not layout.is_contiguous(gradient_state) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cuda", "float32")
        cuda_backend.backward_input(tensor.state(input_gradient), node.plan, tensor.state(gradient),
            tensor.state(input), nil)
        return input_gradient
    end,
    jvp = false,
}

registry.define{
    name = "rms_norm_cuda_rows", arity = 2, parameters = 2, internal = true,
    mixed_dtypes = true, bfloat16 = true,
    shape = function(inputs, epsilon, width)
        assert(type(width) == "number" and width >= 1 and width < 2^53 and width % 1 == 0,
            "rms_norm_cuda_rows width must be a positive integer")
        local input, weight = inputs[1], inputs[2]
        local count = 1
        for _, extent in ipairs(weight.shape) do count = count * extent end
        assert(count == width, "rms_norm_cuda_rows weight shape mismatch")
        return { shape = input.shape, width = width, epsilon = epsilon, rows = input.count / width }
    end,
    forward = { cuda = cuda_backend.forward },
    forward_tracked = { cuda = cuda_backend.forward_tracked },
    save_inputs = { 1, 2 },
    backward = function(gradient, node)
        local input, weight = node.arguments[1], node.arguments[2]
        local gradient_state = tensor.state(gradient)
        if not layout.is_contiguous(gradient_state) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cuda", "float32")
        local weight_gradient = tensor.empty(tensor.state(weight).shape, "cuda", "float32")
        cuda_backend.backward_input(tensor.state(input_gradient), node.plan, tensor.state(gradient),
            tensor.state(input), tensor.state(weight))
        cuda_backend.backward_weight(tensor.state(weight_gradient), node.plan, tensor.state(gradient),
            tensor.state(input), tensor.state(weight))
        return input_gradient, weight_gradient
    end,
    jvp = false,
}

registry.define{
    name = "rms_norm_weighted_cpu_rows", arity = 2, parameters = 2, internal = true,
    shape = function(inputs, epsilon, width)
        assert(type(width) == "number" and width >= 1 and width < 2^53 and width % 1 == 0,
            "rms_norm_weighted_cpu_rows width must be a positive integer")
        local input, weight = inputs[1], inputs[2]
        local count = 1
        for _, extent in ipairs(weight.shape) do count = count * extent end
        assert(count == width, "rms_norm_weighted_cpu_rows weight shape mismatch")
        return { shape = input.shape, width = width, epsilon = epsilon }
    end,
    forward = { cpu = cpu_backend.forward_weighted },
    save_inputs = { 1, 2 },
    backward = function(gradient, node)
        local input, weight = node.arguments[1], node.arguments[2]
        local gradient_state = tensor.state(gradient)
        if not layout.is_contiguous(gradient_state) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cpu", "float32")
        local weight_gradient = tensor.empty(tensor.state(weight).shape, "cpu", "float32")
        cpu_backend.backward_weighted_input(tensor.state(input_gradient), node.plan,
            tensor.state(gradient), tensor.state(input), tensor.state(weight))
        cpu_backend.backward_weighted_weight(tensor.state(weight_gradient), node.plan,
            tensor.state(gradient), tensor.state(input), tensor.state(weight))
        return input_gradient, weight_gradient
    end,
}

registry.define{
    name = "rms_norm_cpu_rows", arity = 1, parameters = 2, internal = true,
    shape = function(inputs, epsilon, width)
        assert(type(width) == "number" and width >= 1 and width < 2^53 and width % 1 == 0,
            "rms_norm_cpu_rows width must be a positive integer")
        return { shape = inputs[1].shape, width = width, epsilon = epsilon }
    end,
    forward = { cpu = cpu_backend.forward },
    save_inputs = { 1 },
    backward = function(gradient, node)
        local value = gradient
        if not layout.is_contiguous(tensor.state(value)) then value = value:to(value:device()) end
        local result = tensor.empty(node.plan.shape, "cpu", "float32")
        cpu_backend.backward(tensor.state(result), node.plan, tensor.state(value),
            tensor.state(node.arguments[1]))
        return result
    end,
}
local functional_options = { normalized_shape = true, weight = true, epsilon = true }
local module_options = { affine = true, device = true, dtype = true, epsilon = true, weight = true }

local function options_for(options, fields)
    assert(options == nil or type(options) == "table", "RMSNorm expects an options table")
    options = options or {}
    for field in pairs(options) do
        assert(fields[field], "unknown RMSNorm option: " .. tostring(field))
    end
    return options
end

local function normalized_shape(value)
    if type(value) == "number" then value = { value } end
    local label = "RMSNorm normalized_shape"
    assert(layout.dense_length(value, label) > 0, label .. " must be nonempty")
    for _, extent in ipairs(value) do
        assert(extent > 0 and extent < 2^53 and extent % 1 == 0, label .. " must contain positive integer extents")
    end
    local _, width = layout.contiguous(value)
    return layout.copy(value), width
end

local function epsilon_value(value)
    if value == nil then return 1e-5 end
    assert(type(value) == "number", "RMSNorm epsilon must be positive and finite in float32")
    value = dtype.scalar(value)
    assert(value > 0 and value < math.huge, "RMSNorm epsilon must be positive and finite in float32")
    return value
end

local function is_float(format)
    return format == "float32" or format == "float64" or format == "bfloat16"
end

local function wide_value(value)
    return value:dtype() == "bfloat16" and value:cast("float32") or value
end

local function normalize_core(input, normalized, width, epsilon, weight)
    local state = tensor.state(input)
    assert(state and #state.shape > 0 and is_float(state.buffer.dtype),
        "RMSNorm input must be a float32, float64, or bfloat16 tensor with at least one axis")
    local shape = state.shape
    if normalized == nil then
        width = shape[#shape]
        assert(width > 0, "RMSNorm final input dimension must be nonempty")
        normalized = { width }
    end
    local first = #shape - #normalized + 1
    local message = "RMSNorm normalized_shape must match the trailing input dimensions"
    assert(first >= 1, message)
    for axis, extent in ipairs(normalized) do assert(shape[first + axis - 1] == extent, message) end

    if weight ~= nil then
        local scale = tensor.state(weight)
        assert(scale and is_float(scale.buffer.dtype) and scale.buffer.device == state.buffer.device,
            "RMSNorm weight must be a float32, float64, or bfloat16 tensor on the input device")
        assert(layout.same_shape(scale.shape, normalized), "RMSNorm weight shape must match normalized_shape")
    end

    local weight_state = weight and tensor.state(weight)
    local cuda_width = width <= cuda_backend.max_width
        or (width <= 4096 and not tape.recording() and (weight_state == nil
            or (state.buffer.dtype == "float32" and weight_state.buffer.dtype == "float32")))
    if state.buffer.device == "cuda" and weight == nil
        and (state.buffer.dtype == "float32" or state.buffer.dtype == "bfloat16")
        and state.count > 0 and cuda_width
        and layout.is_contiguous(state) and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() then
        return registry.call("rms_norm_unweighted_cuda_rows", input, epsilon, width)
    end
    if state.buffer.device == "cuda" and weight_state ~= nil
        and (state.buffer.dtype == "float32" or state.buffer.dtype == "bfloat16")
        and (weight_state.buffer.dtype == "float32" or weight_state.buffer.dtype == "bfloat16")
        and state.count > 0 and cuda_width
        and layout.is_contiguous(state) and layout.is_contiguous(weight_state)
        and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() then
        return registry.call("rms_norm_cuda_rows", input, weight, epsilon, width)
    end
    local wide = wide_value(input)
    local output
    local cpu_fast = state.buffer.device == "cpu"
        and (state.buffer.dtype == "float32" or state.buffer.dtype == "bfloat16")
        and state.count > 0 and width > 0 and layout.is_contiguous(state)
        and not capture.current() and not replay.current() and not registry.higher_order()
        and not registry.forward_active()
    if cpu_fast and weight_state ~= nil
        and (weight_state.buffer.dtype == "float32" or weight_state.buffer.dtype == "bfloat16")
        and layout.is_contiguous(weight_state) then
        local wide_weight = wide_value(weight)
        output = registry.call("rms_norm_weighted_cpu_rows", wide, wide_weight, epsilon, width)
        if state.buffer.dtype == "bfloat16" then output = output:cast("bfloat16") end
        return output
    elseif cpu_fast and weight == nil then
        output = registry.call("rms_norm_cpu_rows", wide, epsilon, width)
        if state.buffer.dtype == "bfloat16" then output = output:cast("bfloat16") end
        return output
    else
        local squares = wide * wide
        local mean
        if #normalized == 1 then
            mean = squares:mean(first, true)
        else
            local broadcast = layout.copy(shape)
            for axis = first, #shape do broadcast[axis] = 1 end
            mean = squares:reshape({ state.count / width, width }):mean(2, true):reshape(broadcast)
        end
        output = wide * (1 / (mean + epsilon):sqrt())
    end
    if weight ~= nil then
        local wide_weight = wide_value(weight)
        if wide_weight:dtype() ~= wide:dtype() then wide_weight = wide_weight:cast(wide:dtype()) end
        output = output * wide_weight
    end
    if state.buffer.dtype == "bfloat16" then output = output:cast("bfloat16") end
    return output
end

local function normalize(input, normalized, width, epsilon, weight)
    local state = tensor.state(input)
    if state ~= nil and state.buffer.device == "cuda"
        and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active()
        and tape.recording() and tape.requires_grad(input) then
        local bytes = state.count * dtype.resolve(state.buffer.dtype).bytes
        if weight ~= nil then
            local weight_state = tensor.state(weight)
            bytes = bytes + weight_state.count * dtype.resolve(weight_state.buffer.dtype).bytes
        end
        if policy.select("rms_norm", bytes) then
            if weight ~= nil then
                local wrapped = remat.wrap(function(input_value, weight_value)
                    return normalize_core(input_value, normalized, width, epsilon, weight_value)
                end)
                return wrapped(input, weight)
            end
            local wrapped = remat.wrap(function(input_value)
                return normalize_core(input_value, normalized, width, epsilon, nil)
            end)
            return wrapped(input)
        end
    end
    return normalize_core(input, normalized, width, epsilon, weight)
end

local function storage_cast(output, input)
    local storage = precision.activation_storage(input:device(), input:dtype(),
        capture.current() ~= nil or replay.current() ~= nil
        or registry.higher_order() or registry.forward_active())
    return storage and output:cast(storage) or output
end

function rms_norm.apply(input, options)
    local config = options_for(options, functional_options)
    local shape, width
    if config.normalized_shape ~= nil then shape, width = normalized_shape(config.normalized_shape) end
    return storage_cast(normalize(input, shape, width, epsilon_value(config.epsilon), config.weight), input)
end

local function forward(self, input)
    return storage_cast(normalize(input, self._shape, self._width, self._epsilon, self.weight), input)
end

function rms_norm.module(shape, options)
    local config = options_for(options, module_options)
    local normalized, width = normalized_shape(shape)
    assert(config.affine == nil or type(config.affine) == "boolean", "RMSNorm affine must be a boolean")
    assert(config.affine ~= false or config.weight == nil, "RMSNorm weight requires affine=true")
    local supplied = tensor.state(config.weight)
    local format = config.dtype
    if format == nil then format = supplied and supplied.buffer.dtype or "float32" end
    assert(is_float(format), "RMSNorm dtype must be float32, float64, or bfloat16")
    local target = binding.device(config.device, config.weight)
    local layer = Module(forward)
    layer._shape, layer._width, layer._epsilon = normalized, width, epsilon_value(config.epsilon)
    if config.affine ~= false then
        local weight = config.weight
        if weight == nil then
            weight = tape.require_grad(tensor.full(normalized, 1, { device = target, dtype = format }), true)
        else
            weight = binding.tensor(weight, normalized, target, format, "RMSNorm weight")
        end
        layer:register_parameter("weight", weight)
    end
    return layer
end

return rms_norm
