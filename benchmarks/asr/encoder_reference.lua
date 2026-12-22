-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Evaluate the fixed speech recipe with Lua numbers and flat arrays. The
-- convolution reads the original signal directly, without materializing windows.
local kernel, stride, padding, width = 25, 2, 12, 64

local function output_frames(frames)
    return math.floor((frames + 2 * padding - kernel) / stride) + 1
end

local function convolution(input, batch, frames, bands, lengths, weight, bias)
    local raw, hidden = {}, {}
    for sample = 0, batch - 1 do
        local sample_offset = sample * frames * bands
        for time = 0, output_frames(frames) - 1 do
            local start = time * stride - padding
            local first = math.max(0, -start)
            local last = math.min(kernel - 1, lengths[sample + 1] - 1 - start)
            for channel = 1, width do
                local sum = bias[channel]
                local filter = (channel - 1) * kernel * bands
                for tap = first, last do
                    local frame = sample_offset + (start + tap) * bands
                    local weights = filter + tap * bands
                    for band = 1, bands do
                        sum = sum + input[frame + band] * weight[weights + band]
                    end
                end
                raw[#raw + 1] = sum
                hidden[#hidden + 1] = math.max(0, sum)
            end
        end
    end
    return raw, hidden
end

local function linear(input, rows, weight, bias, residual)
    local output = {}
    for row = 0, rows - 1 do
        local source = row * width
        for channel, initial in ipairs(bias) do
            local sum, filter = initial, (channel - 1) * width
            for feature = 1, width do
                sum = sum + input[source + feature] * weight[filter + feature]
            end
            if residual then sum = math.max(0, sum + input[source + channel]) end
            output[#output + 1] = sum
        end
    end
    return output
end

return function(input, shape, lengths, parameters)
    local batch, frames, bands = unpack(shape)
    local time = output_frames(frames)
    local rows, classes = batch * time, #parameters[8]
    local stages = {
        { name = "stride-2 convolution", shape = { batch, time, width } },
        { name = "stem ReLU", shape = { rows, width } },
        { name = "first residual block", shape = { rows, width } },
        { name = "second residual block", shape = { rows, width } },
        { name = "classifier logits", shape = { batch, time, classes } },
    }
    stages[1].values, stages[2].values = convolution(input, batch, frames, bands, lengths, parameters[1], parameters[2])
    stages[3].values = linear(stages[2].values, rows, parameters[3], parameters[4], true)
    stages[4].values = linear(stages[3].values, rows, parameters[5], parameters[6], true)
    stages[5].values = linear(stages[4].values, rows, parameters[7], parameters[8], false)
    local encoded = {}
    for i, count in ipairs(lengths) do encoded[i] = output_frames(count) end
    return stages, encoded
end
