-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")

return function(output, plan, inputs)
    if output.count == 0 then return end
    local patches = inputs[1]
    local _, in_h, in_w, kernel_h, kernel_w, channels = unpack(patches.shape)
    local _, height, width = unpack(output.shape)
    local batch_stride, row_stride, col_stride, tap_h, tap_w, channel_stride = unpack(patches.strides)
    local source, target = patches.buffer.data, output.buffer.data
    local decode = dtype.resolve(patches.buffer.dtype).decode
    for index = 0, output.count - 1 do
        local sample = math.floor(index / channels)
        local y = math.floor(sample / width) % height + plan.pad_h
        local x = sample % width + plan.pad_w
        local batch = math.floor(sample / (height * width))
        local base = patches.offset + batch * batch_stride + (index % channels) * channel_stride
        local total = 0
        for ky = 0, kernel_h - 1 do
            local row = y - ky * plan.dilation_h
            if row >= 0 and row < in_h * plan.stride_h and row % plan.stride_h == 0 then
                local offset = base + row / plan.stride_h * row_stride + ky * tap_h
                for kx = 0, kernel_w - 1 do
                    local col = x - kx * plan.dilation_w
                    if col >= 0 and col < in_w * plan.stride_w and col % plan.stride_w == 0 then
                        total = total + decode(source[offset + col / plan.stride_w * col_stride + kx * tap_w])
                    end
                end
            end
        end
        target[index] = total
    end
end
