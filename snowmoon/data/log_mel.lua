-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local fft = require("snowmoon.data.fft")

local function positive_integer(value)
    return type(value) == "number" and value >= 1 and value % 1 == 0
end

local function mel(hertz)
    return math.log(1 + hertz / 700)
end

-- A periodic Hann window and HTK mel triangles integrated on a mel scale.
return function(sample_rate, frame_size, hop_size, bands)
    assert(positive_integer(sample_rate) and positive_integer(frame_size) and frame_size >= 2
        and positive_integer(hop_size) and positive_integer(bands), "invalid log-mel dimensions")
    local fft_size = 2
    while fft_size < frame_size do fft_size = fft_size * 2 end
    local spectrum = fft(fft_size)
    local window, filters = {}, {}
    for i = 1, frame_size do
        window[i] = 0.5 - 0.5 * math.cos(2 * math.pi * (i - 1) / frame_size)
    end
    local mel_step = mel(sample_rate / 2) / (bands + 1)
    for band = 1, bands do
        local first, weights
        for bin = 0, fft_size / 2 do
            local distance = math.abs(mel(bin * sample_rate / fft_size) / mel_step - band)
            if distance < 1 then
                weights = weights or {}
                first = first or (bin + 1)
                weights[#weights + 1] = 1 - distance
            end
        end
        assert(weights, "log-mel filter has no FFT bins")
        filters[band] = { first = first, weights = weights }
    end

    return function(samples, sample_count)
        sample_count = sample_count or #samples
        assert(positive_integer(sample_count) and sample_count >= #samples, "invalid log-mel sample count")
        local values, real, imaginary = {}, {}, {}
        local frames = math.max(1, 1 + math.floor((sample_count - frame_size) / hop_size))
        for frame = 0, frames - 1 do
            spectrum(samples, 1 + frame * hop_size, window, real, imaginary)
            for _, filter in ipairs(filters) do
                local energy = 0
                for i, weight in ipairs(filter.weights) do
                    energy = energy + weight * real[filter.first + i - 1]
                end
                values[#values + 1] = math.log(math.max(energy, 1e-10))
            end
        end
        return values, frames
    end
end
