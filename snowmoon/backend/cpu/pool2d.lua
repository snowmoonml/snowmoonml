-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = {}

local function bounds(index, stride, padding, kernel, length)
    local start = index * stride - padding
    return math.max(0, start), math.min(length, start + kernel)
end

local function covering(index, stride, padding, kernel, windows)
    return math.max(0, math.ceil((index + padding - kernel + 1) / stride)),
        math.min(windows - 1, math.floor((index + padding) / stride))
end

function cpu.forward(output, plan, inputs)
    if output.count == 0 then return end
    local input = inputs[1]
    local batch, out_h, out_w, channels = unpack(plan.shape)
    local _, height, width = unpack(plan.input_shape)
    local stride_n, stride_y, stride_x, stride_c = unpack(input.strides)
    local source, destination = input.buffer.data, output.buffer.data
    local winners = plan.winners and plan.winners.buffer.data
    local index = 0
    for n = 0, batch - 1 do
        for y = 0, out_h - 1 do
            local top, bottom = bounds(y, plan.sh, plan.ph, plan.kh, height)
            for x = 0, out_w - 1 do
                local left, right = bounds(x, plan.sw, plan.pw, plan.kw, width)
                local divisor
                if plan.include_padding then
                    local start_x, start_y = x * plan.sw - plan.pw, y * plan.sh - plan.ph
                    divisor = (math.min(start_y + plan.kh, height + plan.ph) - start_y)
                        * (math.min(start_x + plan.kw, width + plan.pw) - start_x)
                else
                    divisor = (bottom - top) * (right - left)
                end
                for c = 0, channels - 1 do
                    local base = input.offset + n * stride_n + c * stride_c
                    local value, winner = 0, -1
                    for iy = top, bottom - 1 do
                        for ix = left, right - 1 do
                            local sample = source[base + iy * stride_y + ix * stride_x]
                            if plan.maximum then
                                if winner == -1 or (value == value and (sample > value or sample ~= sample)) then
                                    value, winner = sample, iy * width + ix
                                end
                            else
                                value = value + sample
                            end
                        end
                    end
                    destination[index] = plan.maximum and value or value / divisor
                    if winners then winners[index] = winner end
                    index = index + 1
                end
            end
        end
    end
end

function cpu.backward(output, plan, gradient)
    local batch, height, width, channels = unpack(plan.input_shape)
    local _, out_h, out_w = unpack(plan.shape)
    local stride_n, stride_y, stride_x, stride_c = unpack(gradient.strides)
    local winners = plan.winners and plan.winners.buffer.data
    local grad, result = gradient.buffer.data, output.buffer.data
    local index = 0
    for n = 0, batch - 1 do
        for iy = 0, height - 1 do
            local first_y, last_y = covering(iy, plan.sh, plan.ph, plan.kh, out_h)
            for ix = 0, width - 1 do
                local first_x, last_x = covering(ix, plan.sw, plan.pw, plan.kw, out_w)
                for c = 0, channels - 1 do
                    local base = gradient.offset + n * stride_n + c * stride_c
                    local sum = 0
                    for y = first_y, last_y do
                        local top, bottom = bounds(y, plan.sh, plan.ph, plan.kh, height)
                        for x = first_x, last_x do
                            local value = grad[base + y * stride_y + x * stride_x]
                            if plan.maximum then
                                local at = ((n * out_h + y) * out_w + x) * channels + c
                                if winners[at] == iy * width + ix then sum = sum + value end
                            else
                                local left, right = bounds(x, plan.sw, plan.pw, plan.kw, width)
                                local divisor
                                if plan.include_padding then
                                    local start_x, start_y = x * plan.sw - plan.pw, y * plan.sh - plan.ph
                                    divisor = (math.min(start_y + plan.kh, height + plan.ph) - start_y)
                                        * (math.min(start_x + plan.kw, width + plan.pw) - start_x)
                                else
                                    divisor = (bottom - top) * (right - left)
                                end
                                sum = sum + value / divisor
                            end
                        end
                    end
                    result[index] = sum
                    index = index + 1
                end
            end
        end
    end
end

return cpu
