local ffi = require("ffi")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local tensor = require("snowmoon.core.tensor")

local codec = {}
local header = "Snowmoon checkpoint\0\1"
local chunk_size = 1024 * 1024

local function sorted_keys(value)
    local keys = {}
    for key in pairs(value) do
        assert(type(key) == "string" or (type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0),
            "checkpoint table keys must be strings or positive integer indices")
        keys[#keys + 1] = key
    end
    table.sort(keys, function(a, b)
        if type(a) == type(b) then return a < b end
        return type(a) == "number"
    end)
    return keys
end

function codec.write(file, value)
    assert(ffi.abi("le"), "checkpoint format requires a little-endian host")
    local word = ffi.new("uint64_t[1]")
    local function size(n)
        word[0] = n
        assert(file:write(ffi.string(word, 8)))
    end
    local function string_value(s)
        size(#s)
        assert(file:write(s))
    end
    local function write(data, depth)
        assert(depth <= 32, "checkpoint state exceeds 32 levels or contains a cycle")
        local kind = type(data)
        local source = tensor.state(data)
        if source then
            local host = source
            if source.buffer.device ~= "cpu" or not layout.is_contiguous(source) then
                host = tensor.state(data:to("cpu"))
            end
            assert(file:write("T"))
            string_value(host.buffer.dtype)
            size(#host.shape)
            for _, extent in ipairs(host.shape) do size(extent) end
            local bytes = host.count * dtype.resolve(host.buffer.dtype).bytes
            local pointer = ffi.cast("const uint8_t *", host.buffer.data + host.offset)
            for offset = 0, bytes - 1, chunk_size do
                assert(file:write(ffi.string(pointer + offset, math.min(chunk_size, bytes - offset))))
            end
        elseif kind == "table" then
            assert(not getmetatable(data), "checkpoint state requires plain tables")
            local keys = sorted_keys(data)
            assert(file:write("M"))
            size(#keys)
            for _, key in ipairs(keys) do
                write(key, depth + 1)
                write(data[key], depth + 1)
            end
        elseif kind == "string" then
            assert(file:write("S"))
            string_value(data)
        elseif kind == "number" then
            assert(math.abs(data) < math.huge, "checkpoint scalar must be finite")
            assert(file:write("N"))
            string_value(("%a"):format(data))
        elseif kind == "boolean" then
            assert(file:write(data and "+" or "-"))
        else
            error("unsupported checkpoint value: " .. kind)
        end
    end
    assert(file:write(header))
    write(value, 0)
end

function codec.read(file)
    assert(ffi.abi("le"), "checkpoint format requires a little-endian host")
    local start = assert(file:seek())
    local remaining = assert(file:seek("end")) - start
    assert(file:seek("set", start))
    local word = ffi.new("uint64_t[1]")
    local function bytes(count)
        assert(count <= remaining, "truncated checkpoint")
        remaining = remaining - count
        if count == 0 then return "" end
        local data = file:read(count)
        assert(data and #data == count, "truncated checkpoint")
        return data
    end
    local function size()
        ffi.copy(word, bytes(8), 8)
        assert(word[0] < 9007199254740992ULL, "checkpoint size exceeds exact integer range")
        return tonumber(word[0])
    end
    local function read_tensor()
        local name_size = size()
        assert(name_size <= 8, "invalid checkpoint tensor dtype")
        local name = bytes(name_size)
        local element_size = dtype.resolve(name).bytes
        local rank, shape = size(), {}
        assert(rank <= math.floor(remaining / 8), "truncated checkpoint shape")
        for axis = 1, rank do shape[axis] = size() end
        local _, count = layout.contiguous(shape)
        local length = count * element_size
        assert(length <= remaining, "truncated checkpoint tensor")
        local value = tensor.empty(shape, "cpu", name)
        local pointer = ffi.cast("uint8_t *", tensor.state(value).buffer.data)
        for offset = 0, length - 1, chunk_size do
            local part = bytes(math.min(chunk_size, length - offset))
            ffi.copy(pointer + offset, part, #part)
        end
        return value
    end
    local function read(depth)
        assert(depth <= 32, "checkpoint state exceeds 32 levels")
        local tag = bytes(1)
        if tag == "T" then return read_tensor() end
        if tag == "S" then return bytes(size()) end
        if tag == "+" then return true end
        if tag == "-" then return false end
        if tag == "N" then
            local length = size()
            assert(length <= 32, "invalid checkpoint number")
            local value = tonumber(bytes(length))
            assert(value and math.abs(value) < math.huge, "invalid checkpoint number")
            return value
        end
        assert(tag == "M", "invalid checkpoint value tag")
        local entries, result = size(), {}
        assert(entries <= math.floor(remaining / 2), "truncated checkpoint table")
        for _ = 1, entries do
            local key = read(depth + 1)
            assert(type(key) == "string" or (type(key) == "number" and key >= 1 and key % 1 == 0),
                "invalid checkpoint table key")
            assert(result[key] == nil, "duplicate checkpoint table key")
            result[key] = read(depth + 1)
        end
        return result
    end
    assert(bytes(#header) == header, "unsupported Snowmoon checkpoint format")
    local result = read(0)
    assert(remaining == 0, "trailing checkpoint data")
    return result
end

return codec
