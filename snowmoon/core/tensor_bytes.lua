-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local bit = require("bit")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local tensor = require("snowmoon.core.tensor")

local payload = {}
local chunk_size = 1024 * 1024

function payload.write(file, value)
    local state = tensor.state(value)
    if state.count == 0 then return end
    if state.buffer.device ~= "cpu" or not layout.is_contiguous(state) then
        value = value:to("cpu")
        state = tensor.state(value)
    end
    local length = state.count * dtype.resolve(state.buffer.dtype).bytes
    local pointer = ffi.cast("const uint8_t *", state.buffer.data + state.offset)
    for offset = 0, length - 1, chunk_size do
        assert(file:write(ffi.string(pointer + offset, math.min(chunk_size, length - offset))))
    end
end

function payload.read(bytes, shape, name, length)
    local value = tensor.empty(shape, "cpu", name)
    local pointer = ffi.cast("uint8_t *", tensor.state(value).buffer.data)
    for offset = 0, length - 1, chunk_size do
        local part = bytes(math.min(chunk_size, length - offset))
        ffi.copy(pointer + offset, part, #part)
    end
    return value
end

local function widen_half(bits)
    local sign = bit.lshift(bit.band(bits, 0x8000), 16)
    local exponent = bit.band(bits, 0x7c00)
    local fraction = bit.band(bits, 0x03ff)
    if exponent == 0 then
        if fraction == 0 then return sign end
        local mantissa, power = math.frexp(fraction)
        return bit.bor(sign, bit.lshift(power + 102, 23), mantissa * 2^24 - 2^23)
    end
    if exponent == 0x7c00 then
        -- Use a quiet NaN that LuaJIT can safely expose as a Lua number.
        return fraction ~= 0 and 0x7fc00000 or bit.bor(sign, 0x7f800000)
    end
    return bit.bor(sign, bit.lshift(exponent, 13) + 0x38000000, bit.lshift(fraction, 13))
end

local function read_narrow_as_float(bytes, shape, length, expand)
    local value = tensor.empty(shape, "cpu", "float32")
    local target = ffi.cast("uint32_t *", tensor.state(value).buffer.data)
    for offset = 0, length - 1, chunk_size do
        local part = bytes(math.min(chunk_size, length - offset))
        local input = ffi.cast("const uint16_t *", part)
        for index = 0, #part / 2 - 1 do target[offset / 2 + index] = expand(input[index]) end
    end
    return value
end

function payload.read_half_as_float(bytes, shape, length)
    return read_narrow_as_float(bytes, shape, length, widen_half)
end

function payload.read_bfloat16_as_float(bytes, shape, length)
    return read_narrow_as_float(bytes, shape, length, function(bits) return bit.lshift(bits, 16) end)
end

local function read_converted(bytes, shape, length, output_dtype, element_size, write)
    local value = tensor.empty(shape, "cpu", output_dtype)
    local target = tensor.state(value).buffer.data
    local block = math.floor(chunk_size / element_size) * element_size
    for offset = 0, length - 1, block do
        local count = math.min(block, length - offset)
        local part = bytes(count)
        for index = 0, count / element_size - 1 do
            write(target, offset / element_size + index, part, index)
        end
    end
    return value
end

local function signed(byte, bits)
    local limit = 2 ^ (bits - 1)
    return byte >= limit and byte - 2 ^ bits or byte
end

function payload.read_uint8_as_int32(bytes, shape, length)
    return read_converted(bytes, shape, length, "int32", 1, function(target, index, part, slot)
        ffi.cast("int32_t *", target)[index] = ffi.cast("const uint8_t *", part)[slot]
    end)
end

function payload.read_int8_as_int32(bytes, shape, length)
    return read_converted(bytes, shape, length, "int32", 1, function(target, index, part, slot)
        ffi.cast("int32_t *", target)[index] = signed(ffi.cast("const uint8_t *", part)[slot], 8)
    end)
end

function payload.read_uint16_as_int32(bytes, shape, length)
    return read_converted(bytes, shape, length, "int32", 2, function(target, index, part, slot)
        ffi.cast("int32_t *", target)[index] = ffi.cast("const uint16_t *", part)[slot]
    end)
end

function payload.read_int16_as_int32(bytes, shape, length)
    return read_converted(bytes, shape, length, "int32", 2, function(target, index, part, slot)
        ffi.cast("int32_t *", target)[index] = signed(ffi.cast("const uint16_t *", part)[slot], 16)
    end)
end

function payload.read_uint32_as_int64(bytes, shape, length)
    return read_converted(bytes, shape, length, "int64", 4, function(target, index, part, slot)
        ffi.cast("int64_t *", target)[index] = ffi.cast("int64_t", ffi.cast("const uint32_t *", part)[slot])
    end)
end

local function read_float8(bytes, shape, length, exponent_bits, mantissa_bits, bias, finite_only)
    local exponent_mask = (1 << exponent_bits) - 1
    local mantissa_mask = (1 << mantissa_bits) - 1
    local half_mantissa = 2 ^ (mantissa_bits - 1)
    return read_converted(bytes, shape, length, "float32", 1, function(target, index, part, slot)
        local byte = ffi.cast("const uint8_t *", part)[slot]
        local sign = byte >= 128
        local exponent = math.floor((byte % 128) / (1 << mantissa_bits))
        local mantissa = byte % (1 << mantissa_bits)
        local value
        if exponent == exponent_mask then
            if finite_only then
                if mantissa == mantissa_mask then
                    value = 0 / 0
                else
                    value = (1 + mantissa / (1 << mantissa_bits)) * 2 ^ (exponent - bias)
                end
            elseif mantissa == 0 then
                value = math.huge
            else
                value = 0 / 0
            end
        elseif exponent == 0 then
            value = mantissa * 2 ^ (1 - bias - mantissa_bits)
        else
            value = (1 + mantissa / (1 << mantissa_bits)) * 2 ^ (exponent - bias)
        end
        if sign and value == value then value = -value end
        ffi.cast("float *", target)[index] = value
    end)
end

function payload.read_float8_e4m3_as_float32(bytes, shape, length)
    return read_float8(bytes, shape, length, 4, 3, 7, true)
end

function payload.read_float8_e5m2_as_float32(bytes, shape, length)
    return read_float8(bytes, shape, length, 5, 2, 15, false)
end

return payload
