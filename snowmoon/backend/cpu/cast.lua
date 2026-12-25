-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local bit = require("bit")
local dtype = require("snowmoon.core.dtype")
local elementwise = require("snowmoon.backend.cpu.elementwise")
local ffi = require("ffi")
local layout = require("snowmoon.core.layout")

return function(output, _, inputs)
    local source = inputs[1]
    local target = output.buffer
    if target.dtype == source.buffer.dtype then
        if layout.is_contiguous(source) then
            if output.count > 0 then
                ffi.copy(target.data, source.buffer.data + source.offset,
                    output.count * dtype.resolve(target.dtype).bytes)
            end
        else
            elementwise.pack(target.data, source)
        end
        return
    end
    local convert = dtype.copy_converter(source.buffer.dtype, target.dtype)
    if layout.is_contiguous(source) then
        local source_type, target_type = source.buffer.dtype, target.dtype
        if source_type == "float32" and target_type == "bfloat16" then
            local input = ffi.cast("const uint32_t *", source.buffer.data)
            local output_data = ffi.cast("uint16_t *", target.data)
            local source_offset = source.offset
            for index = 0, output.count - 1 do
                local bits = input[source_offset + index]
                local high = bit.rshift(bits, 16)
                if bit.band(bits, 0x7fffffff) > 0x7f800000 then
                    output_data[index] = bit.bor(high, 0x40)
                else
                    output_data[index] = bit.rshift(bits + 0x7fff + bit.band(high, 1), 16)
                end
            end
            return
        elseif source_type == "bfloat16" and target_type == "float32" then
            local input = ffi.cast("const uint16_t *", source.buffer.data)
            local output_data = ffi.cast("uint32_t *", target.data)
            local source_offset = source.offset
            for index = 0, output.count - 1 do
                output_data[index] = bit.lshift(input[source_offset + index], 16)
            end
            return
        elseif source_type == "float64" and target_type == "float32" then
            local input = ffi.cast("const double *", source.buffer.data)
            local output_data = ffi.cast("float *", target.data)
            local source_offset = source.offset
            for index = 0, output.count - 1 do
                output_data[index] = input[source_offset + index]
            end
            return
        elseif source_type == "float32" and target_type == "float64" then
            local input = ffi.cast("const float *", source.buffer.data)
            local output_data = ffi.cast("double *", target.data)
            local source_offset = source.offset
            for index = 0, output.count - 1 do
                output_data[index] = input[source_offset + index]
            end
            return
        elseif source_type == "int32" and target_type == "float32" then
            local input = ffi.cast("const int32_t *", source.buffer.data)
            local output_data = ffi.cast("float *", target.data)
            local source_offset = source.offset
            for index = 0, output.count - 1 do
                output_data[index] = input[source_offset + index]
            end
            return
        elseif source_type == "int32" and target_type == "float64" then
            local input = ffi.cast("const int32_t *", source.buffer.data)
            local output_data = ffi.cast("double *", target.data)
            local source_offset = source.offset
            for index = 0, output.count - 1 do
                output_data[index] = input[source_offset + index]
            end
            return
        elseif source_type == "float32" and target_type == "float16" then
            local input = ffi.cast("const uint32_t *", source.buffer.data)
            local input_float = ffi.cast("const float *", source.buffer.data)
            local output_data = ffi.cast("uint16_t *", target.data)
            local source_offset = source.offset
            local encode = dtype.resolve("float16").encode
            for index = 0, output.count - 1 do
                local bits = input[source_offset + index]
                local exponent = bit.band(bit.rshift(bits, 23), 0xff)
                local mantissa = bit.band(bits, 0x7fffff)
                local sign = bit.band(bit.rshift(bits, 16), 0x8000)
                if exponent == 255 then
                    output_data[index] = mantissa ~= 0 and 0x7e00 or bit.bor(sign, 0x7c00)
                elseif exponent >= 113 and exponent <= 142 then
                    local half_exponent = exponent - 112
                    local high = bit.rshift(mantissa, 13)
                    local remainder = bit.band(mantissa, 0x1fff)
                    if remainder > 0x1000 or (remainder == 0x1000 and bit.band(high, 1) == 1) then
                        high = high + 1
                        if high == 0x400 then
                            high = 0
                            half_exponent = half_exponent + 1
                        end
                    end
                    if half_exponent >= 31 then
                        output_data[index] = bit.bor(sign, 0x7c00)
                    else
                        output_data[index] = bit.bor(sign, bit.lshift(half_exponent, 10), high)
                    end
                elseif exponent > 142 then
                    output_data[index] = bit.bor(sign, 0x7c00)
                else
                    output_data[index] = encode(input_float[source_offset + index])
                end
            end
            return
        elseif source_type == "float16" and target_type == "float32" then
            local input = ffi.cast("const uint16_t *", source.buffer.data)
            local output_data = ffi.cast("uint32_t *", target.data)
            local output_float = ffi.cast("float *", target.data)
            local source_offset = source.offset
            local decode = dtype.resolve("float16").decode
            for index = 0, output.count - 1 do
                local bits = input[source_offset + index]
                local exponent = bit.band(bit.rshift(bits, 10), 0x1f)
                local fraction = bit.band(bits, 0x3ff)
                local sign = bit.band(bit.lshift(bits, 16), 0x80000000)
                if exponent >= 1 and exponent <= 30 then
                    output_data[index] = bit.bor(sign, bit.lshift(exponent + 112, 23), bit.lshift(fraction, 13))
                elseif exponent == 0 and fraction == 0 then
                    output_data[index] = sign
                else
                    output_float[index] = decode(bits)
                end
            end
            return
        end
        local data, target_data = source.buffer.data, target.data
        local source_offset = source.offset
        for index = 0, output.count - 1 do
            target_data[index] = convert(data[source_offset + index])
        end
        return
    end
    for index = 0, output.count - 1 do
        local offset = layout.offset(index, source.shape, source.strides, source.offset)
        target.data[index] = convert(source.buffer.data[offset])
    end
end
