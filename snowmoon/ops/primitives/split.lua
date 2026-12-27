-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local layout = require("snowmoon.core.layout")
local tensor = require("snowmoon.core.tensor")

local function split_axis(input, axis)
    local state = assert(tensor.state(input), "splitting expects an input tensor")
    axis = axis == nil and 1 or axis
    if type(axis) == "number" and axis < 0 and math.abs(axis) < 2^53 and axis % 1 == 0 then
        axis = #state.shape + axis + 1
    end
    layout.index(axis, #state.shape, "split axis")
    return axis, state.shape[axis]
end

local function split(input, sizes, axis)
    local extent
    axis, extent = split_axis(input, axis)
    local sections = {}
    if type(sizes) == "table" then
        layout.dense_length(sizes, "split sizes")
        local total = 0
        for _, size in ipairs(sizes) do
            assert(size >= 0 and size <= extent and size % 1 == 0, "split sizes must be non-negative integers within the axis extent")
            total = total + size
            assert(total <= extent, "split sizes must sum to the axis extent")
        end
        assert(total == extent, "split sizes must sum to the axis extent")
        local offset = 0
        for index, size in ipairs(sizes) do
            sections[index] = input:slice(axis, offset + 1, offset + size)
            offset = offset + size
        end
    else
        layout.index(sizes, 2^53 - 1, "split size")
        if extent == 0 then return { input:slice(axis, 1, 0) } end
        for first = 1, extent, sizes do
            sections[#sections + 1] = input:slice(axis, first, math.min(first - 1 + sizes, extent))
        end
    end
    return sections
end

local function chunk(input, count, axis)
    local extent
    axis, extent = split_axis(input, axis)
    layout.index(count, 2^53 - 1, "chunk count")
    local remainder = extent % count
    local base = (extent - remainder) / count
    local sections, offset = {}, 0
    for index = 1, count do
        local size = base + (index <= remainder and 1 or 0)
        sections[index] = input:slice(axis, offset + 1, offset + size)
        offset = offset + size
    end
    return sections
end

return { split = split, chunk = chunk }
