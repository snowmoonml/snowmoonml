-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local normalize_rows = require("snowmoon.ops.composites.layer_norm")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")
local cpu_layer_norm = require("snowmoon.backend.cpu.layer_norm")
local cpu_plain = require("snowmoon.backend.cpu.group_norm_plain")
local cuda_group_norm = require("snowmoon.backend.cuda.group_norm")

local function wide_value(value)
    return value:dtype() == "bfloat16" and value:cast("float32") or value
end

local function storage_cast(output, input_state)
    local storage = precision.activation_storage(input_state.buffer.device, input_state.buffer.dtype,
        capture.current() ~= nil or replay.current() ~= nil
        or registry.higher_order() or registry.forward_active())
    return storage and output:cast(storage) or output
end

local function channel_parameter(value, affine_shape, channels, device, name)
    local state = tensor.state(value)
    assert(state and (state.buffer.dtype == "float32" or state.buffer.dtype == "float64"
            or state.buffer.dtype == "bfloat16")
        and state.buffer.device == device and layout.same_shape(state.shape, { channels }),
        name .. " must be a per-channel float32, float64, or bfloat16 tensor on the input device")
    local wide = wide_value(value)
    if not layout.is_contiguous(tensor.state(wide)) then
        wide = wide:clone({ memory_format = "contiguous" })
    end
    return wide:reshape(affine_shape)
end

local function grouped_mean(value, width)
    if width > 1 then value = value:mean(4, true) end
    return value:mean(2, true)
end

local function plain_shape(inputs, epsilon, groups, channels, before, after, label)
    local input = inputs[1]
    local shape = input.shape
    assert(type(groups) == "number" and groups >= 1 and groups % 1 == 0,
        label .. " groups must be a positive integer")
    assert(type(channels) == "number" and channels >= 1 and channels % 1 == 0 and channels % groups == 0,
        label .. " channels must be divisible by groups")
    assert(type(before) == "number" and before >= 1 and before % 1 == 0,
        label .. " before must be a positive integer")
    assert(type(after) == "number" and after >= 1 and after % 1 == 0,
        label .. " after must be a positive integer")
    assert(#shape >= 2 and shape[1] > 0 and shape[1] * before * channels * after == input.count,
        label .. " shape mismatch")
    return { shape = shape, epsilon = epsilon, groups = groups, channels = channels,
        channels_per_group = channels / groups, before = before, after = after, batch = shape[1] }
end

registry.define{
    name = "group_norm_plain_cpu_rows", arity = 1, parameters = 5, internal = true,
    shape = function(inputs, epsilon, groups, channels, before, after)
        return plain_shape(inputs, epsilon, groups, channels, before, after, "group_norm_plain_cpu_rows")
    end,
    forward = { cpu = cpu_plain.forward },
    save_inputs = { 1 },
    backward = function(gradient, node)
        local gradient_state = tensor.state(gradient)
        if not layout.is_contiguous(gradient_state) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cpu", "float32")
        cpu_plain.backward_input(tensor.state(input_gradient), node.plan, tensor.state(gradient),
            tensor.state(node.arguments[1]))
        return input_gradient
    end,
    jvp = false,
}

registry.define{
    name = "group_norm_plain_cuda_rows", arity = 1, parameters = 5, internal = true,
    shape = function(inputs, epsilon, groups, channels, before, after)
        return plain_shape(inputs, epsilon, groups, channels, before, after, "group_norm_plain_cuda_rows")
    end,
    forward = { cuda = cuda_group_norm.forward_plain },
    save_inputs = { 1 },
    backward = function(gradient, node)
        local gradient_state = tensor.state(gradient)
        if gradient_state.buffer.dtype ~= "float32" then gradient = gradient:cast("float32") end
        if not layout.is_contiguous(tensor.state(gradient)) then gradient = gradient:to(gradient:device()) end
        local inputs = { tensor.state(node.arguments[1]) }
        local input_gradient = tensor.empty(node.plan.shape, "cuda", "float32")
        cuda_group_norm.backward_input_plain(tensor.state(input_gradient), node.plan,
            tensor.state(gradient), inputs)
        return input_gradient
    end,
    jvp = false,
}

registry.define{
    name = "group_norm_affine_cpu_rows", arity = 3, parameters = 5, internal = true,
    shape = function(inputs, epsilon, groups, channels, before, after)
        local input, weight, bias = inputs[1], inputs[2], inputs[3]
        local shape = input.shape
        assert(type(groups) == "number" and groups >= 1 and groups % 1 == 0,
            "group_norm_affine_cpu_rows groups must be a positive integer")
        assert(type(channels) == "number" and channels >= 1 and channels % 1 == 0 and channels % groups == 0,
            "group_norm_affine_cpu_rows channels must be divisible by groups")
        assert(type(before) == "number" and before >= 1 and before % 1 == 0,
            "group_norm_affine_cpu_rows before must be a positive integer")
        assert(type(after) == "number" and after >= 1 and after % 1 == 0,
            "group_norm_affine_cpu_rows after must be a positive integer")
        local weight_count, bias_count = 1, 1
        for _, extent in ipairs(weight.shape) do weight_count = weight_count * extent end
        for _, extent in ipairs(bias.shape) do bias_count = bias_count * extent end
        assert(weight_count == channels and bias_count == channels,
            "group_norm_affine_cpu_rows parameter shape mismatch")
        assert(#shape >= 2 and shape[1] > 0 and shape[1] * before * channels * after == input.count,
            "group_norm_affine_cpu_rows shape mismatch")
        return { shape = shape, epsilon = epsilon, groups = groups, channels = channels,
            channels_per_group = channels / groups, before = before, after = after,
            batch = shape[1] }
    end,
    forward = { cpu = cpu_layer_norm.forward_group_affine },
    save_inputs = { 1, 2, 3 },
    backward = function(gradient, node)
        local weight, bias = node.arguments[2], node.arguments[3]
        local gradient_state = tensor.state(gradient)
        if not layout.is_contiguous(gradient_state) then gradient = gradient:to(gradient:device()) end
        local input_gradient = tensor.empty(node.plan.shape, "cpu", "float32")
        cpu_layer_norm.backward_group_affine_input(tensor.state(input_gradient), node.plan,
            tensor.state(gradient), tensor.state(node.arguments[1]), tensor.state(weight))
        local weight_gradient = tensor.empty(tensor.state(weight).shape, "cpu", "float32")
        local bias_gradient = tensor.empty(tensor.state(bias).shape, "cpu", "float32")
        cpu_layer_norm.backward_group_affine_weight(tensor.state(weight_gradient),
            tensor.state(bias_gradient), node.plan, tensor.state(gradient), tensor.state(node.arguments[1]))
        return input_gradient, weight_gradient, bias_gradient
    end,
    jvp = false,
}

registry.define{
    name = "group_norm_affine_cuda_rows", arity = 3, parameters = 5, internal = true,
    shape = function(inputs, epsilon, groups, channels, before, after)
        local input, weight, bias = inputs[1], inputs[2], inputs[3]
        local shape = input.shape
        assert(type(groups) == "number" and groups >= 1 and groups % 1 == 0,
            "group_norm_affine_cuda_rows groups must be a positive integer")
        assert(type(channels) == "number" and channels >= 1 and channels % 1 == 0 and channels % groups == 0,
            "group_norm_affine_cuda_rows channels must be divisible by groups")
        assert(type(before) == "number" and before >= 1 and before % 1 == 0,
            "group_norm_affine_cuda_rows before must be a positive integer")
        assert(type(after) == "number" and after >= 1 and after % 1 == 0,
            "group_norm_affine_cuda_rows after must be a positive integer")
        local weight_count, bias_count = 1, 1
        for _, extent in ipairs(weight.shape) do weight_count = weight_count * extent end
        for _, extent in ipairs(bias.shape) do bias_count = bias_count * extent end
        assert(weight_count == channels and bias_count == channels,
            "group_norm_affine_cuda_rows parameter shape mismatch")
        assert(#shape >= 2 and shape[1] > 0 and shape[1] * before * channels * after == input.count,
            "group_norm_affine_cuda_rows shape mismatch")
        return { shape = shape, epsilon = epsilon, groups = groups, channels = channels,
            channels_per_group = channels / groups, before = before, after = after,
            batch = shape[1] }
    end,
    forward = { cuda = cuda_group_norm.forward },
    save_inputs = { 1, 2, 3 },
    backward = function(gradient, node)
        local weight, bias = node.arguments[2], node.arguments[3]
        local gradient_state = tensor.state(gradient)
        if gradient_state.buffer.dtype ~= "float32" then gradient = gradient:cast("float32") end
        if not layout.is_contiguous(tensor.state(gradient)) then gradient = gradient:to(gradient:device()) end
        local inputs = { tensor.state(node.arguments[1]), tensor.state(weight), tensor.state(bias) }
        local input_gradient = tensor.empty(node.plan.shape, "cuda", "float32")
        cuda_group_norm.backward_input(tensor.state(input_gradient), node.plan,
            tensor.state(gradient), inputs)
        local weight_gradient = tensor.empty(tensor.state(weight).shape, "cuda", "float32")
        local bias_gradient = tensor.empty(tensor.state(bias).shape, "cuda", "float32")
        cuda_group_norm.backward_weight(tensor.state(weight_gradient), tensor.state(bias_gradient),
            node.plan, tensor.state(gradient), inputs)
        return input_gradient, weight_gradient, bias_gradient
    end,
    jvp = false,
}

return function(input, channels, groups, axis, epsilon, weight, bias, name)
    local state = tensor.state(input)
    local format = state and state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        name .. " input must be a float32, float64, or bfloat16 tensor")
    local shape, minimum_rank = state.shape, groups and 2 or 3
    assert(#shape >= minimum_rank, name .. " expects a batched tensor of rank at least " .. minimum_rank)
    axis = axis or #shape
    layout.index(axis, #shape, name .. " channel axis")
    assert(axis ~= 1, name .. " channel axis must follow the batch axis")

    local batch, width = shape[1], shape[axis]
    assert(width > 0 and (channels == nil or channels == width), name .. " channel count does not match the input")
    assert(groups == nil or width % groups == 0, name .. " groups must divide the channel count")
    local before, after, affine = 1, 1, {}
    for dimension, extent in ipairs(shape) do
        affine[dimension] = dimension == axis and width or 1
        if dimension > 1 and dimension < axis then before = before * extent end
        if dimension > axis then after = after * extent end
    end
    if groups then
        assert(before * after > 0, name .. " spatial dimensions must be nonempty")
    else
        assert(before * after > 1, name .. " requires more than one spatial value per channel")
        groups = width
    end

    local device = state.buffer.device
    if weight ~= nil then weight = channel_parameter(weight, affine, width, device, name .. " weight") end
    if bias ~= nil then bias = channel_parameter(bias, affine, width, device, name .. " bias") end

    local wide = wide_value(input)
    if not layout.is_contiguous(tensor.state(wide)) then
        wide = wide:clone({ memory_format = "contiguous" })
    end
    if weight ~= nil and weight:dtype() ~= wide:dtype() then weight = weight:cast(wide:dtype()) end
    if bias ~= nil and bias:dtype() ~= wide:dtype() then bias = bias:cast(wide:dtype()) end
    local group_width = width / groups * after
    local row_width = before * group_width
    local output
    if (device == "cpu" or device == "cuda")
        and (state.buffer.dtype == "float32" or state.buffer.dtype == "bfloat16")
        and weight ~= nil and bias ~= nil and state.count > 0 and width > 0
        and layout.is_contiguous(state)
        and tensor.state(weight).buffer.dtype == "float32"
        and tensor.state(bias).buffer.dtype == "float32"
        and layout.is_contiguous(tensor.state(weight))
        and layout.is_contiguous(tensor.state(bias))
        and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() then
        output = registry.call(device == "cuda" and "group_norm_affine_cuda_rows"
            or "group_norm_affine_cpu_rows", wide, weight, bias, epsilon,
            groups, width, before, after)
        if format == "bfloat16" then return output:cast("bfloat16") end
        return storage_cast(output, state)
    end
    if (device == "cpu" or device == "cuda")
        and (state.buffer.dtype == "float32" or state.buffer.dtype == "bfloat16")
        and weight == nil and bias == nil and state.count > 0 and width > 0
        and layout.is_contiguous(state)
        and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() then
        output = registry.call(device == "cuda" and "group_norm_plain_cuda_rows"
            or "group_norm_plain_cpu_rows", wide, epsilon, groups, width, before, after)
        if format == "bfloat16" then return output:cast("bfloat16") end
        return storage_cast(output, state)
    end
    if before == 1 or groups == 1 then
        output = normalize_rows(wide:reshape({ batch * groups, row_width }), 2, row_width, epsilon)
    else
        -- Keep the original channel layout. Each group reduces the spatial
        -- prefix and the channel-group suffix, leaving batch and group intact.
        local values = wide:reshape({ batch, before, groups, group_width })
        local centered = values - grouped_mean(values, group_width)
        local variance = grouped_mean(centered * centered, group_width)
        output = centered / (variance + epsilon):sqrt()
    end
    output = output:reshape(shape)
    if weight then output = output * weight end
    if bias then output = output + bias end
    if format == "bfloat16" then return output:cast("bfloat16") end
    return storage_cast(output, state)
end
