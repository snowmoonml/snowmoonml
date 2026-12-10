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
    pointer = ffi.typeof("float *"),
    bytes = ffi.sizeof("float"),
    encode = identity,
    decode = identity,
}

local bfloat16 = {
    name = "bfloat16",
    pointer = ffi.typeof("uint16_t *"),
    bytes = ffi.sizeof("uint16_t"),
    encode = encode_bfloat16,
    decode = decode_bfloat16,
}

local dtype = {}
local formats = { float32 = float32, bfloat16 = bfloat16 }

function dtype.resolve(name)
    return assert(formats[name == nil and "float32" or name], "expected dtype 'float32' or 'bfloat16'")
end

function dtype.scalar(value)
    return tonumber(ffi.cast("float", value))
end

return dtype
