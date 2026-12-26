-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local copy = require("snowmoon.backend.cpu.elementwise")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")

local indexed = {}

local function each_index(plan, indices, visit)
    local data = indices.buffer.data
    local minimum = plan.zero_padding and 0 or 1
    for item = 0, indices.count - 1 do
        local label = data[layout.offset(item, indices.shape, indices.strides, indices.offset)]
        assert(label >= minimum and label <= plan.classes, plan.label .. " class out of range")
        local index = tonumber(label) - 1
        local row, column = index, 0
        if plan.by_row then row, column = item, index end
        visit(item, row, column)
    end
end

function indexed.forward(output, plan, inputs)
    local matrix, indices = inputs[1], inputs[2]
    local source, result = matrix.buffer.data, output.buffer.data
    local row_stride, column_stride = unpack(matrix.strides)
    local width = plan.width
    each_index(plan, indices, function(item, row, column)
        if row == -1 then
            ffi.fill(result + item * width, width * dtype.resolve(output.buffer.dtype).bytes)
        else
            local base = matrix.offset + row * row_stride + column * column_stride
            for dim = 0, width - 1 do result[item * width + dim] = source[base + dim * column_stride] end
        end
    end)
end

function indexed.backward(output, plan, indices, gradient)
    if output.count == 0 then return end
    local result, source = output.buffer.data, gradient.buffer.data
    ffi.fill(result, output.count * dtype.resolve(output.buffer.dtype).bytes)
    local width, columns = plan.width, output.shape[2]
    each_index(plan, indices, function(item, row, column)
        if row == -1 then return end
        for dim = 0, width - 1 do
            local at = layout.offset(item * width + dim, gradient.shape, gradient.strides, gradient.offset)
            local to = row * columns + column + dim
            result[to] = result[to] + source[at]
        end
    end)
end

local function axis_offsets(plan, indices, offset, visit)
    local shape, data = indices.shape, indices.buffer.data
    for item = 0, indices.count - 1 do
        local at = layout.offset(item, shape, indices.strides, indices.offset)
        local index = data[at]
        assert(index >= 1 and index <= plan.extent, plan.error)
        local from = layout.offset(item, shape, plan.outer_strides, offset)
        visit(item, from + (tonumber(index) - 1) * plan.axis_stride)
    end
end

function indexed.gather(output, plan, inputs)
    local values, indices = inputs[1], inputs[2]
    local source, result = values.buffer.data, output.buffer.data
    axis_offsets(plan, indices, values.offset, function(item, from) result[item] = source[from] end)
end

local function scatter_into(output, plan, indices, updates, add, check_duplicate)
    local source, result = updates.buffer.data, output.buffer.data
    local visited = check_duplicate and {} or nil
    local duplicate = false
    axis_offsets(plan, indices, output.offset, function(item, to)
        if visited then
            if visited[to] then
                duplicate = true
                return
            end
            visited[to] = true
        end
        local at = layout.offset(item, updates.shape, updates.strides, updates.offset)
        local value = source[at]
        result[to] = add and (result[to] + value) or value
    end)
    assert(not duplicate, "scatter has duplicate destinations")
end

function indexed.gather_backward(output, plan, indices, gradient)
    scatter_into(output, plan, indices, gradient, true, false)
end

function indexed.scatter(output, plan, inputs, trusted)
    copy.pack(output.buffer.data, inputs[1])
    scatter_into(output, plan, inputs[2], inputs[3], plan.add, not plan.add and not trusted)
end

return indexed
