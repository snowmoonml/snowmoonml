-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local layout = require("snowmoon.core.layout")

local function normalize_axis(axis, rank)
    if type(axis) == "number" and axis == axis and axis < 0
        and math.abs(axis) < 2^53 and axis % 1 == 0 then
        return rank + axis + 1
    end
    return axis
end

local function reduction(input, axis, keepdim)
    assert(keepdim == nil or type(keepdim) == "boolean", "keepdim must be a boolean")
    local result, output_strides = {}, {}
    if type(axis) == "table" then
        local rank, count = #input.shape, layout.dense_length(axis, "reduction axes")
        local selected, normalized = {}, {}
        for index, dimension in ipairs(axis) do
            dimension = normalize_axis(dimension, rank)
            layout.index(dimension, rank, "dimension")
            assert(not selected[dimension], "duplicate reduction dimension")
            selected[dimension], normalized[index] = true, dimension
        end
        axis = normalized
        if count == 1 then return reduction(input, axis[1], keepdim) end
        if count > 0 and count == rank then return reduction(input, nil, keepdim) end

        local axes, kept_shape, reduce_shape, reduce_strides = {}, {}, {}, {}
        local reduction_count = 1
        for dimension, extent in ipairs(input.shape) do
            if selected[dimension] then
                axes[#axes + 1], kept_shape[dimension] = dimension, 1
                reduce_shape[#reduce_shape + 1] = extent
                reduce_strides[#reduce_strides + 1] = input.strides[dimension]
                reduction_count = reduction_count * extent
                if keepdim then result[#result + 1], output_strides[#output_strides + 1] = 1, 0 end
            else
                kept_shape[dimension] = extent
                result[#result + 1], output_strides[#output_strides + 1] = extent, input.strides[dimension]
            end
        end
        return {
            shape = result, output_strides = output_strides, axes = axes, kept_shape = kept_shape, keepdim = keepdim,
            reduction_shape = reduce_shape, reduction_strides = reduce_strides, reduction_count = reduction_count,
        }
    end
    if axis == nil then
        if keepdim then
            for dimension = 1, #input.shape do
                result[dimension], output_strides[dimension] = 1, 0
            end
        end
        return {
            shape = result, output_strides = output_strides, keepdim = keepdim,
            reduction_shape = input.shape, reduction_strides = input.strides, reduction_count = input.count,
        }
    end

    axis = normalize_axis(axis, #input.shape)
    layout.index(axis, #input.shape, "dimension")
    for dimension, extent in ipairs(input.shape) do
        if dimension ~= axis then
            result[#result + 1] = extent
            output_strides[#output_strides + 1] = input.strides[dimension]
        elseif keepdim then
            result[#result + 1] = 1
            output_strides[#output_strides + 1] = 0
        end
    end
    return {
        shape = result, output_strides = output_strides, axis = axis, keepdim = keepdim,
        reduction_shape = { input.shape[axis] }, reduction_strides = { input.strides[axis] },
        reduction_count = input.shape[axis],
    }
end

return reduction
