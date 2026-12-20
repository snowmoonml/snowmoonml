local ffi = require("ffi")
local bit = require("bit")

local float_bits = ffi.typeof("union { float value; uint32_t bits; }")

local function identity(value)
    return value
end

local function encode_bfloat16(value)
    local bits = ffi.new(float_bits, { value = value }).bits
    local high = bit.rshift(bits, 16)
    if bit.band(bits, 0x7fffffff) > 0x7f800000 then
        return bit.bor(high, 0x40)
    end
    -- Add half an ulp, with halfway cases rounded to an even low bit.
    return bit.rshift(bits + 0x7fff + bit.band(high, 1), 16)
end

local function decode_bfloat16(bits)
    return ffi.new(float_bits, { bits = bits * 65536 }).value
end

local float32 = {
    name = "float32",
    copy_code = 0,
    pointer = ffi.typeof("float *"),
    bytes = ffi.sizeof("float"),
    encode = identity,
    decode = identity,
}

local bfloat16 = {
    name = "bfloat16",
    copy_code = 1,
    pointer = ffi.typeof("uint16_t *"),
    bytes = ffi.sizeof("uint16_t"),
    encode = encode_bfloat16,
    decode = decode_bfloat16,
}

local function encode_int32(value)
    assert(type(value) == "number" and value >= -2^31 and value < 2^31 and value % 1 == 0,
        "expected an exact int32 value")
    return value
end

local function encode_int64(value)
    if ffi.istype("int64_t", value) then return value end
    assert(type(value) == "number" and value > -2^53 and value < 2^53 and value % 1 == 0,
        "expected an exact int64 value; use a signed LuaJIT LL literal for large values")
    return value
end

local int32 = {
    name = "int32", copy_code = 2, pointer = ffi.typeof("int32_t *"), bytes = 4,
    encode = encode_int32, decode = identity, integer = true,
}
local int64 = {
    name = "int64", copy_code = 3, pointer = ffi.typeof("int64_t *"), bytes = 8,
    encode = encode_int64, decode = identity, integer = true,
}

local boolean = {
    name = "bool", copy_code = 4, pointer = ffi.typeof("uint8_t *"), bytes = 1,
    encode = function(value)
        assert(type(value) == "boolean" or value == 0 or value == 1, "expected a boolean or 0 or 1")
        return (value == true or value == 1) and 1 or 0
    end,
    decode = function(value) return value ~= 0 end,
}

local dtype = {}
local formats = { float32 = float32, bfloat16 = bfloat16, int32 = int32, int64 = int64, bool = boolean }

function dtype.resolve(name)
    return assert(formats[name == nil and "float32" or name], "expected dtype 'float32', 'bfloat16', 'int32', 'int64', or 'bool'")
end

function dtype.is_integer(name)
    return name == "int32" or name == "int64"
end

function dtype.is_floating(name)
    return name == "float32" or name == "bfloat16"
end

function dtype.promote(left, right)
    if left == right then return left end
    if left == "bool" then return right end
    if right == "bool" then return left end
    if left == "float32" or right == "float32" then return "float32" end
    if left == "bfloat16" or right == "bfloat16" then return "bfloat16" end
    return "int64"
end

function dtype.can_cast_safely(source, target)
    return source == target or source == "bool" or (source == "bfloat16" and target == "float32")
        or (source == "int32" and target == "int64")
end

local function int64_to_float32(value)
    local negative = value < 0LL
    local magnitude = ffi.cast("uint64_t", value)
    if negative then magnitude = 0ULL - magnitude end
    if magnitude <= 9007199254740992ULL then return dtype.scalar(value) end

    -- Converting through a Lua number can round a wide integer twice.
    local _, exponent = math.frexp(tonumber(magnitude / 4294967296ULL))
    local step = ffi.cast("uint64_t", 2^(exponent + 32 - 24))
    local significant, remainder, halfway = magnitude / step, magnitude % step, step / 2ULL
    if remainder > halfway or (remainder == halfway and significant % 2ULL == 1ULL) then
        significant = significant + 1ULL
    end
    local rounded = tonumber(significant) * tonumber(step)
    return negative and -rounded or rounded
end

function dtype.copy_converter(source, target)
    if source == target then return identity end
    local decode = dtype.resolve(source).decode
    if target == "bool" then return function(raw) return decode(raw) ~= 0 and 1 or 0 end end
    if source == "bool" then
        local encode = dtype.resolve(target).encode
        return function(raw) return encode(raw ~= 0 and 1 or 0) end
    end
    if target == "float32" or target == "bfloat16" then
        local encode = dtype.resolve(target).encode
        local to_float32 = source == "int64" and int64_to_float32 or dtype.scalar
        return function(raw) return encode(to_float32(decode(raw))) end
    end

    if source == "int32" and target == "int64" then return identity end
    local limit = target == "int32" and 2^31 or 2^63
    local ctype = target == "int32" and "int32_t" or "int64_t"
    return function(raw)
        local value = decode(raw)
        assert(value >= -limit and value < limit, "concat cast value out of range for " .. target)
        return ffi.cast(ctype, value)
    end
end

function dtype.scalar(value)
    return tonumber(ffi.cast("float", value))
end

return dtype
