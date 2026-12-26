-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local dtype = require("snowmoon.core.dtype")

local backend = {}

local function read(vector, index)
    return vector.buffer.data[vector.offset + index * vector.strides[1]]
end

local function ranges(plan, indices, offsets, visit)
    assert(read(offsets, 0) == 0 and read(offsets, plan.bags) == indices.count,
        "EmbeddingBag offsets must start at 0 and end at the number of IDs")
    local first = 0
    local minimum = plan.zero_padding and 0 or 1
    for bag = 0, plan.bags - 1 do
        local endpoint = read(offsets, bag + 1)
        assert(endpoint >= first and endpoint <= indices.count, "EmbeddingBag offsets must be nondecreasing and in range")
        local last = tonumber(endpoint)
        local count = last - first
        for item = first, last - 1 do
            local id = read(indices, item)
            assert(id >= minimum and id <= plan.classes, "EmbeddingBag ID out of range")
            if id == 0 then count = count - 1 end
        end
        visit(bag, first, last, count)
        first = last
    end
end

function backend.forward(output, plan, inputs)
    local weight, indices, offsets, samples = unpack(inputs)
    local result, source = output.buffer.data, weight.buffer.data
    local width, row_stride, column_stride = plan.width, unpack(weight.strides)
    local totals = {}
    ranges(plan, indices, offsets, function(bag, first, last, count)
        for column = 1, width do totals[column] = 0 end
        for item = first, last - 1 do
            local row = tonumber(read(indices, item)) - 1
            if row >= 0 then
                local base = weight.offset + row * row_stride
                local scale = samples and read(samples, item) or 1
                for column = 1, width do
                    totals[column] = totals[column] + source[base + (column - 1) * column_stride] * scale
                end
            end
        end
        local divisor = plan.mean and math.max(count, 1) or 1
        for column = 1, width do result[bag * width + column - 1] = totals[column] / divisor end
    end)
end

function backend.backward(weight_grad, sample_grad, plan, inputs, gradient)
    local weight, indices, offsets, samples = unpack(inputs)
    local result = weight_grad and weight_grad.buffer.data
    local sample_result = sample_grad and sample_grad.buffer.data
    if result then ffi.fill(result, weight_grad.count * dtype.resolve(weight_grad.buffer.dtype).bytes) end
    local source, upstream = weight.buffer.data, gradient.buffer.data
    local width, row_stride, column_stride = plan.width, unpack(weight.strides)
    ranges(plan, indices, offsets, function(bag, first, last, count)
        local from = gradient.offset + bag * gradient.strides[1]
        local mean_scale = plan.mean and 1 / math.max(count, 1) or 1
        for item = first, last - 1 do
            local row = tonumber(read(indices, item)) - 1
            local sample_total = 0
            if row >= 0 then
                local scale = samples and read(samples, item) or mean_scale
                local base = weight.offset + row * row_stride
                for column = 0, width - 1 do
                    local value = upstream[from + column * gradient.strides[2]]
                    if result then
                        local index = row * width + column
                        result[index] = result[index] + value * scale
                    end
                    if sample_result then sample_total = sample_total + value * source[base + column * column_stride] end
                end
            end
            if sample_result then sample_result[item] = sample_total end
        end
    end)
end


local function layout_ranges(plan, ids, offsets, visit)
    for bag = 0, plan.bags - 1 do
        local first = tonumber(read(offsets, bag))
        local last = tonumber(read(offsets, bag + 1))
        visit(bag, first, last)
    end
end

function backend.layout_tokens(output, plan, inputs)
    local ids, offsets = inputs[1], inputs[2]
    local result = output.buffer.data
    layout_ranges(plan, ids, offsets, function(bag, first, last)
        for item = first, last - 1 do result[item] = bag + 1 end
    end)
end

function backend.layout_scales(output, plan, inputs)
    local ids, offsets = inputs[1], inputs[2]
    local result = output.buffer.data
    layout_ranges(plan, ids, offsets, function(_, first, last)
        local count = last - first
        if plan.mean and plan.zero_padding then
            for item = first, last - 1 do
                if tonumber(read(ids, item)) == 0 then count = count - 1 end
            end
        end
        local scale = plan.mean and (count > 0 and 1 / count or 0) or 1
        for item = first, last - 1 do
            local id = tonumber(read(ids, item))
            result[item] = (plan.zero_padding and id == 0) and 0 or scale
        end
    end)
end

return backend
