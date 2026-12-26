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
return function(sample_rate, frame_size, hop_size, bands, options)
    assert(positive_integer(sample_rate) and positive_integer(frame_size) and frame_size >= 2
        and positive_integer(hop_size) and positive_integer(bands), "invalid log-mel dimensions")
    assert(options == nil or type(options) == "table", "log_mel options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "fmin" or key == "fmax" or key == "power" or key == "amin" or key == "channels",
            "unknown log_mel option: " .. tostring(key))
    end
    local channels = options.channels == nil and 1 or options.channels
    assert(positive_integer(channels) and channels <= 65535,
        "log_mel channels must be a positive integer up to 65535")
    local function finite(value, label)
        assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
            "log_mel " .. label .. " must be a finite number")
        return value
    end
    local fmin = finite(options.fmin == nil and 0 or options.fmin, "fmin")
    local fmax = finite(options.fmax == nil and sample_rate / 2 or options.fmax, "fmax")
    assert(fmin >= 0 and fmin < fmax and fmax <= sample_rate / 2,
        "log_mel requires 0 <= fmin < fmax <= Nyquist")
    local power = finite(options.power == nil and 2 or options.power, "power")
    assert(power > 0, "log_mel power must be positive")
    local amin = finite(options.amin == nil and 1e-10 or options.amin, "amin")
    assert(amin > 0, "log_mel amin must be positive")
    local fft_size = 2
    while fft_size < frame_size do fft_size = fft_size * 2 end
    local spectrum = fft(fft_size)
    local window, filters = {}, {}
    for i = 1, frame_size do
        window[i] = 0.5 - 0.5 * math.cos(2 * math.pi * (i - 1) / frame_size)
    end
    local mel_min, mel_max = mel(fmin), mel(fmax)
    local mel_step = (mel_max - mel_min) / (bands + 1)
    for band = 1, bands do
        local first, weights
        for bin = 0, fft_size / 2 do
            local hertz = bin * sample_rate / fft_size
            if hertz >= fmin and hertz <= fmax then
                local distance = math.abs((mel(hertz) - mel_min) / mel_step - band)
                if distance < 1 then
                    weights = weights or {}
                    first = first or (bin + 1)
                    weights[#weights + 1] = 1 - distance
                end
            end
        end
        assert(weights, "log-mel filter has no FFT bins")
        filters[band] = { first = first, weights = weights }
    end

    return function(samples, sample_count)
        sample_count = sample_count or #samples
        assert(positive_integer(sample_count) and sample_count >= #samples, "invalid log-mel sample count")
        if channels > 1 then
            assert(sample_count % channels == 0, "log_mel sample_count must be a multiple of channels")
            local mixed = {}
            local frame_count = sample_count / channels
            for frame = 0, frame_count - 1 do
                local total = 0
                for channel = 0, channels - 1 do
                    total = total + (samples[frame * channels + channel + 1] or 0)
                end
                mixed[frame + 1] = total / channels
            end
            samples = mixed
            sample_count = frame_count
        end
        local values, real, imaginary = {}, {}, {}
        local frames = math.max(1, 1 + math.floor((sample_count - frame_size) / hop_size))
        for frame = 0, frames - 1 do
            spectrum(samples, 1 + frame * hop_size, window, real, imaginary)
            for _, filter in ipairs(filters) do
                local energy = 0
                for i, weight in ipairs(filter.weights) do
                    local bin = real[filter.first + i - 1]
                    energy = energy + weight * (power == 2 and bin or bin ^ (power / 2))
                end
                values[#values + 1] = math.log(math.max(energy, amin))
            end
        end
        return values, frames
    end
end
