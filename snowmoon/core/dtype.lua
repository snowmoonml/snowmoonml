-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local bit = require("bit")

local float_bits = ffi.typeof("union { float value; uint32_t bits; }")
local float_scratch = ffi.new(float_bits)

local function identity(value)
    return value
end

local function encode_bfloat16(value)
    float_scratch.value = value
    local bits = float_scratch.bits
    local high = bit.rshift(bits, 16)
    if bit.band(bits, 0x7fffffff) > 0x7f800000 then
        return bit.bor(high, 0x40)
    end
    -- Add half an ulp, with halfway cases rounded to an even low bit.
    return bit.rshift(bits + 0x7fff + bit.band(high, 1), 16)
end

local function decode_bfloat16(bits)
    float_scratch.bits = bits * 65536
    return float_scratch.value
end

local function round_even(value)
    local whole = math.floor(value)
    local remainder = value - whole
    if remainder > 0.5 or (remainder == 0.5 and whole % 2 == 1) then return whole + 1 end
    return whole
end

local function encode_float16(value)
    if value ~= value then return 0x7e00 end
    local sign = (value < 0 or (value == 0 and 1 / value < 0)) and 0x8000 or 0
    local magnitude = math.abs(value)
    if magnitude >= 65520 then return sign + 0x7c00 end
    if magnitude < 2^-14 then return sign + round_even(magnitude * 2^24) end
    local fraction, exponent = math.frexp(magnitude)
    return sign + (exponent + 13) * 1024 + round_even(fraction * 2048)
end

local function decode_float16(bits)
    local sign = bits >= 0x8000 and -1 or 1
    local exponent = math.floor(bits / 1024) % 32
    local fraction = bits % 1024
    if exponent == 0 then
        if fraction == 0 then return sign == -1 and -0.0 or 0.0 end
        return math.ldexp(sign * fraction, -24)
    end
    if exponent == 31 then return fraction == 0 and sign * math.huge or 0 / 0 end
    return sign * math.ldexp(1024 + fraction, exponent - 25)
end

local float32 = {
    name = "float32",
    copy_code = 0,
    pointer = ffi.typeof("float *"),
    bytes = ffi.sizeof("float"),
    encode = identity,
    decode = identity,
}

local float64 = {
    name = "float64",
    copy_code = 5,
    pointer = ffi.typeof("double *"),
    bytes = ffi.sizeof("double"),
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

local float16 = {
    name = "float16",
    copy_code = 6,
    pointer = ffi.typeof("uint16_t *"),
    bytes = ffi.sizeof("uint16_t"),
    encode = encode_float16,
    decode = decode_float16,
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
local formats = { float32 = float32, float64 = float64, float16 = float16, bfloat16 = bfloat16, int32 = int32, int64 = int64, bool = boolean }

function dtype.resolve(name)
    return assert(formats[name == nil and "float32" or name], "expected dtype 'float32', 'float64', 'float16', 'bfloat16', 'int32', 'int64', or 'bool'")
end

function dtype.is_integer(name)
    return name == "int32" or name == "int64"
end

function dtype.is_floating(name)
    return name == "float32" or name == "float64" or dtype.is_narrow_float(name)
end

function dtype.is_narrow_float(name)
    return name == "bfloat16" or name == "float16"
end

function dtype.gradient(name)
    return name == "float64" and "float64" or "float32"
end

function dtype.promote(left, right)
    if left == right then return left end
    if left == "bool" then return right end
    if right == "bool" then return left end
    if left == "float64" or right == "float64" then return "float64" end
    if left == "float32" or right == "float32" then return "float32" end
    if dtype.is_narrow_float(left) and dtype.is_narrow_float(right) then return "float32" end
    if left == "bfloat16" or right == "bfloat16" then return "bfloat16" end
    if left == "float16" or right == "float16" then return "float16" end
    return "int64"
end

function dtype.can_cast_safely(source, target)
    return source == target or source == "bool" or (dtype.is_narrow_float(source) and target == "float32")
        or (source == "int32" and target == "int64")
        or (target == "float64" and (source == "float32" or dtype.is_narrow_float(source) or source == "int32"))
end

local function int64_to_float32(value)
    local negative = value < 0LL
    local magnitude = ffi.cast("uint64_t", value)
    if negative then magnitude = 0ULL - magnitude end
    -- This range is exactly representable as a Lua number. Keep the cdata
    -- conversion separate from the scalar float cast on LuaJIT traces.
    if magnitude <= 9007199254740992ULL then return dtype.scalar(tonumber(value)) end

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
    if target == "float64" then return function(raw) return tonumber(decode(raw)) end end
    if target == "float16" then return function(raw) return encode_float16(tonumber(decode(raw))) end end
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
        assert(value >= -limit and value < limit, "cast value out of range for " .. target)
        return ffi.cast(ctype, value)
    end
end

function dtype.scalar(value, name)
    if name == "float64" then return value end
    return tonumber(ffi.cast("float", value))
end

-- Keep the mixed Lua number to C float conversion in the interpreter on arm64.
-- LuaJIT tracing can crash while compiling deep scalar-heavy graphs on that target.
if jit and jit.arch == "arm64" then jit.off(dtype.scalar) end

return dtype
