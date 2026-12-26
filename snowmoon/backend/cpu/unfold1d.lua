-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local dtype = require("snowmoon.core.dtype")

local function dilated(output, input, plan)
    local batches, windows, width, channels = unpack(output.shape)
    local batch_stride, time_stride, channel_stride = unpack(input.strides)
    local time = input.shape[2]
    local values, result = input.buffer.data, output.buffer.data
    local byte_width = dtype.resolve(input.buffer.dtype).bytes
    local to = 0
    for batch = 0, batches - 1 do
        local base = input.offset + batch * batch_stride
        for window = 0, windows - 1 do
            local start = window * plan.step - plan.padding
            for tap = 0, width - 1 do
                local frame = start + tap * plan.dilation
                if frame >= 0 and frame < time then
                    local from = base + frame * time_stride
                    for channel = 0, channels - 1 do result[to + channel] = values[from + channel * channel_stride] end
                else
                    ffi.fill(result + to, channels * byte_width)
                end
                to = to + channels
            end
        end
    end
end

return function(output, plan, inputs)
    if output.count == 0 then return end
    local source = inputs[1]
    if plan.dilation ~= 1 then return dilated(output, source, plan) end
    local input, result = source.buffer.data, output.buffer.data
    local byte_width = dtype.resolve(source.buffer.dtype).bytes
    local _, time, channels = unpack(source.shape)
    local batches, windows, width = unpack(output.shape)
    local batch_stride, time_stride, channel_stride = unpack(source.strides)
    local dense_time = channel_stride == 1 and time_stride == channels
    for batch = 0, batches - 1 do
        local base = source.offset + batch * batch_stride
        for window = 0, windows - 1 do
            local start = window * plan.step - plan.padding
            local first, last = math.max(start, 0), math.min(start + width, time)
            local target = (batch * windows + window) * width * channels
            if first >= last then
                ffi.fill(result + target, width * channels * byte_width)
            else
                local prefix = (first - start) * channels
                local copied = (last - first) * channels
                if prefix > 0 then ffi.fill(result + target, prefix * byte_width) end
                if dense_time then
                    ffi.copy(result + target + prefix, input + base + first * time_stride, copied * byte_width)
                else
                    for frame = first, last - 1 do
                        local from = base + frame * time_stride
                        local to = target + (frame - start) * channels
                        for channel = 0, channels - 1 do result[to + channel] = input[from + channel * channel_stride] end
                    end
                end
                local suffix = width * channels - prefix - copied
                if suffix > 0 then ffi.fill(result + target + prefix + copied, suffix * byte_width) end
            end
        end
    end
end
