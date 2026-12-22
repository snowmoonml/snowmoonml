-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local reference = {}

function reference.indices(shape, visit, prefix, axis)
    prefix, axis = prefix or {}, axis or 1
    if axis > #shape then
        visit(prefix)
        return
    end
    for index = 1, shape[axis] do
        prefix[axis] = index
        reference.indices(shape, visit, prefix, axis + 1)
    end
end

function reference.values(tensor)
    local values = {}
    reference.indices(tensor:shape(), function(index)
        values[#values + 1] = tensor:get(unpack(index))
    end)
    return values
end

function reference.broadcast_value(values, shape, index)
    local offset, leading = 0, #index - #shape
    for axis, extent in ipairs(shape) do
        local coordinate = extent == 1 and 1 or index[axis + leading]
        offset = offset * extent + coordinate - 1
    end
    return values[offset + 1]
end

function reference.softmax(values)
    local maximum, total, output = -math.huge, 0, {}
    for _, value in ipairs(values) do maximum = math.max(maximum, value) end
    for index, value in ipairs(values) do
        output[index] = math.exp(value - maximum)
        total = total + output[index]
    end
    for index, value in ipairs(output) do output[index] = value / total end
    return output
end

function reference.dot(left, right)
    local sum = 0
    for index, value in ipairs(left) do sum = sum + value * right[index] end
    return sum
end

return reference
