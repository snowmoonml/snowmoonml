-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local layout = {}

function layout.copy(array)
    local result = {}
    for axis = 1, #array do
        result[axis] = array[axis]
    end
    return result
end

function layout.dense_length(array, label, accepts_extra_value)
    local message = label .. (accepts_extra_value and " must be a dense array" or " must be a dense numeric array")
    assert(type(array) == "table", message)
    local length, count = #array, 0
    for index, value in next, array do
        assert(type(index) == "number" and index >= 1 and index <= length and index % 1 == 0
            and (type(value) == "number" or (accepts_extra_value and accepts_extra_value(value))), message)
        count = count + 1
    end
    assert(count == length, message)
    return length
end

function layout.contiguous(shape)
    local strides, stride, empty = {}, 1, false
    for axis = #shape, 1, -1 do
        local extent = shape[axis]
        assert(extent >= 0 and extent % 1 == 0, "shape dimensions must be non-negative integers")
        strides[axis] = stride
        empty = empty or extent == 0
        stride = stride * math.max(extent, 1)
        assert(stride < 2^53, "shape exceeds exact integer range")
    end
    return strides, empty and 0 or stride
end

function layout.same_shape(left, right)
    if #left ~= #right then
        return false
    end
    for axis = 1, #left do
        if left[axis] ~= right[axis] then
            return false
        end
    end
    return true
end

function layout.is_contiguous(state)
    if state.count == 0 then
        return true
    end
    local expected = layout.contiguous(state.shape)
    for axis, extent in ipairs(state.shape) do
        if extent > 1 and state.strides[axis] ~= expected[axis] then
            return false
        end
    end
    return true
end

function layout.is_non_overlapping_and_dense(state)
    if layout.is_contiguous(state) then return true end
    local axes = {}
    for axis, extent in ipairs(state.shape) do
        if extent > 1 then axes[#axes + 1] = axis end
    end
    table.sort(axes, function(a, b) return state.strides[a] < state.strides[b] end)
    local expected = 1
    for _, axis in ipairs(axes) do
        if state.strides[axis] ~= expected then return false end
        expected = expected * state.shape[axis]
    end
    return true
end

function layout.index(index, size, label)
    assert(type(index) == "number" and index >= 1 and index <= size and index % 1 == 0,
        label .. " out of range")
    return index
end

-- Map a row-major logical index to a zero-based storage index.
function layout.offset(index, shape, strides, base)
    local offset = base
    for axis = #shape, 1, -1 do
        local extent = shape[axis]
        offset = offset + (index % extent) * strides[axis]
        index = math.floor(index / extent)
    end
    return offset
end

return layout
