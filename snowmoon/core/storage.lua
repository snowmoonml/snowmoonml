-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local memory = require("snowmoon.core.memory")
local dtype = require("snowmoon.core.dtype")

local storage = {}

-- Construction writes may use the host mapping before a buffer has been submitted.
local function host_visible(buffer)
    return buffer.device == "cpu" or buffer.device == "metal"
end

function storage.new(count, dtype, device)
    local data, native = memory.allocate(count, dtype, device)
    return { data = data, native = native, dtype = dtype.name, device = device, version = 0 }
end

function storage.record_index_bounds(buffer, minimum, maximum)
    if minimum >= 0 and maximum < 2^53 then
        buffer.index_limit, buffer.index_version = tonumber(maximum), buffer.version
        buffer.has_padding = minimum == 0
    end
end

function storage.populate(buffer, count, values)
    if count == 0 then
        return
    end
    local format = dtype.resolve(buffer.dtype)
    local encode = format.encode
    local direct = host_visible(buffer)
    local data = direct and buffer.data or memory.allocate(count, format, "cpu")
    if format.integer then
        local minimum = encode(values[1])
        local maximum = minimum
        data[0] = minimum
        for index = 2, count do
            local value = encode(values[index])
            if value < minimum then minimum = value end
            if value > maximum then maximum = value end
            data[index - 1] = value
        end
        storage.record_index_bounds(buffer, minimum, maximum)
    else
        for index = 1, count do
            data[index - 1] = encode(values[index])
        end
    end
    if not direct then
        memory.copy(buffer.data, buffer.device, data, "cpu", count * format.bytes)
    end
end

function storage.fill(buffer, count, format, value)
    if count == 0 then return end
    local bytes = count * format.bytes
    if value == 0 and (format.integer or 1 / value > 0) then
        memory.zero(buffer.data, buffer.device, bytes, buffer)
        return
    end
    local direct = host_visible(buffer)
    local data = direct and buffer.data or memory.allocate(count, format, "cpu")
    for index = 0, count - 1 do
        data[index] = value
    end
    if not direct then
        memory.copy(buffer.data, buffer.device, data, "cpu", bytes)
    end
end

function storage.sequence(buffer, count, format, value_at, minimum, maximum)
    if count == 0 then return end
    local direct = host_visible(buffer)
    local data = direct and buffer.data or memory.allocate(count, format, "cpu")
    for index = 0, count - 1 do
        data[index] = value_at(index)
    end
    if minimum ~= nil then storage.record_index_bounds(buffer, minimum, maximum) end
    if not direct then
        memory.copy(buffer.data, buffer.device, data, "cpu", count * format.bytes)
    end
end

function storage.indices_valid(buffer, classes, zero_padding)
    return buffer.index_limit ~= nil and buffer.index_version == buffer.version and buffer.index_limit <= classes
        and (zero_padding or not buffer.has_padding)
end

function storage.get(buffer, index)
    local format = dtype.resolve(buffer.dtype)
    if buffer.device == "cpu" then
        return format.decode(buffer.data[index])
    end
    local host = memory.allocate(1, format, "cpu")
    memory.copy(host, "cpu", buffer.data + index, buffer.device, format.bytes)
    return format.decode(host[0])
end

function storage.set(buffer, index, value)
    local format = dtype.resolve(buffer.dtype)
    local encoded = format.encode(value)
    if buffer.device == "cpu" then
        buffer.data[index] = encoded
        return
    end
    local host = memory.allocate(1, format, "cpu")
    host[0] = encoded
    memory.copy(buffer.data + index, buffer.device, host, "cpu", format.bytes)
end

return storage
