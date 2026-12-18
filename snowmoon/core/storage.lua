local memory = require("snowmoon.core.memory")
local dtype = require("snowmoon.core.dtype")

local storage = {}

function storage.new(count, dtype, device)
    local data = memory.allocate(count, dtype, device)
    return { data = data, dtype = dtype.name, device = device, version = 0 }
end

function storage.populate(buffer, count, values, fill, index_limit, zero_padding)
    if count == 0 then
        return
    end
    local format = dtype.resolve(buffer.dtype)
    if values == nil and fill == 0 and 1 / fill > 0 then
        memory.zero(buffer.data, buffer.device, count * format.bytes)
        return
    end
    local encode = format.encode
    local data = buffer.device == "cpu" and buffer.data or memory.allocate(count, format, "cpu")
    if index_limit then
        local minimum = zero_padding and 0 or 1
        for index = 1, count do
            local value = values[index]
            assert(value >= minimum and value <= index_limit and value % 1 == 0, "host index class out of range")
            if value == 0 then buffer.has_padding = true end
            data[index - 1] = value
        end
    elseif values and format.integer then
        local minimum, maximum = nil, nil
        for index = 1, count do
            local value = encode(values[index])
            if minimum == nil or value < minimum then minimum = value end
            if maximum == nil or value > maximum then maximum = value end
            data[index - 1] = value
        end
        if minimum >= 1 and maximum < 2^53 then
            buffer.index_limit, buffer.index_version = tonumber(maximum), buffer.version
        end
    elseif values then
        for index = 1, count do
            data[index - 1] = encode(values[index])
        end
    else
        local encoded = encode(fill)
        for index = 0, count - 1 do
            data[index] = encoded
        end
    end
    if buffer.device ~= "cpu" then
        memory.copy(buffer.data, buffer.device, data, "cpu", count * format.bytes)
    end
    if index_limit then
        buffer.index_limit, buffer.index_version = index_limit, buffer.version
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
