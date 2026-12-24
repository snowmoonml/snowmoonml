-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local layout = require("snowmoon.core.layout")

local broadcast = {}

function broadcast.extent(left, right, axis)
    assert(left == right or left == 1 or right == 1, "shapes cannot broadcast at dimension " .. axis)
    return left == 1 and right or left
end

function broadcast.shape(inputs)
    if #inputs == 2 then
        local left, right = inputs[1], inputs[2]
        if #left.shape == #right.shape and layout.same_shape(left.shape, right.shape) then
            local simple = true
            for axis = 1, #left.shape do
                if left.shape[axis] <= 1 then simple = false; break end
            end
            if simple then
                return { shape = layout.copy(left.shape), input_strides = { left.strides, right.strides } }
            end
        end
    end
    local rank = 0
    for _, input in ipairs(inputs) do
        rank = math.max(rank, #input.shape)
    end

    local shape, strides = {}, {}
    for index = 1, #inputs do
        strides[index] = {}
    end
    for axis = 1, rank do
        local extent = 1
        for index, input in ipairs(inputs) do
            local input_axis = axis - (rank - #input.shape)
            local size = input.shape[input_axis] or 1
            extent = broadcast.extent(extent, size, axis)
            strides[index][axis] = size == 1 and 0 or input.strides[input_axis]
        end
        shape[axis] = extent
    end
    return { shape = shape, input_strides = strides }
end

function broadcast.to(input, shape)
    local plan = broadcast.shape({ input, { shape = shape, strides = layout.contiguous(shape) } })
    assert(layout.same_shape(plan.shape, shape), "cannot broadcast to the requested shape")
    return plan.input_strides[1]
end

return broadcast
