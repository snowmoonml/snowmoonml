-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local layout = require("snowmoon.core.layout")
local normalize_rows = require("snowmoon.ops.composites.layer_norm")
local tensor = require("snowmoon.core.tensor")

local function float32(value)
    return value:dtype() == "float32" and value or value:cast("float32")
end

local function channel_parameter(value, affine_shape, channels, device, name)
    local state = tensor.state(value)
    assert(state and (state.buffer.dtype == "float32" or state.buffer.dtype == "bfloat16")
        and state.buffer.device == device and layout.same_shape(state.shape, { channels }),
        name .. " must be a per-channel float32 or bfloat16 tensor on the input device")
    local wide = float32(value)
    if not layout.is_contiguous(tensor.state(wide)) then
        wide = wide:clone({ memory_format = "contiguous" })
    end
    return wide:reshape(affine_shape)
end

local function grouped_mean(value, width)
    if width > 1 then value = value:mean(4, true) end
    return value:mean(2, true)
end

return function(input, channels, groups, axis, epsilon, weight, bias, name)
    local state = tensor.state(input)
    local format = state and state.buffer.dtype
    assert(format == "float32" or format == "bfloat16", name .. " input must be a float32 or bfloat16 tensor")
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

    local wide = float32(input)
    if not layout.is_contiguous(tensor.state(wide)) then
        wide = wide:clone({ memory_format = "contiguous" })
    end
    local group_width = width / groups * after
    local output
    if before == 1 or groups == 1 then
        local row_width = before * group_width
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
    return format == "float32" and output or output:cast("bfloat16")
end
