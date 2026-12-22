-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local speech = require("examples.asr.librispeech_data")

local rate, frame_size, hop, fft_size, bands = 16000, 400, 160, 512, 40

local function reference_pcm(path)
    assert(ffi.abi("le"), "the PCM reference requires a little-endian host")
    local file = assert(io.open(path, "rb"))
    local bytes = assert(file:read("*a"))
    assert(file:close())
    assert(#bytes > 0 and #bytes % 2 == 0, "invalid reference PCM length")
    local count = #bytes / 2
    local pcm = ffi.new("int16_t[?]", count)
    ffi.copy(pcm, bytes, #bytes)
    local samples = {}
    for i = 1, count do samples[i] = pcm[i - 1] / 32768 end
    return samples
end

local function mel(hertz)
    return 2595 * math.log10(1 + hertz / 700)
end

local function reference_log_mel(samples)
    local cosine, sine = {}, {}
    for bin = 0, fft_size / 2 do
        local real, imaginary = {}, {}
        for tap = 0, frame_size - 1 do
            local window = math.sin(math.pi * tap / frame_size) ^ 2
            local angle = -2 * math.pi * bin * tap / fft_size
            real[tap + 1], imaginary[tap + 1] = window * math.cos(angle), window * math.sin(angle)
        end
        cosine[bin + 1], sine[bin + 1] = real, imaginary
    end

    local knots, filters = {}, {}
    for knot = 0, bands + 1 do knots[knot] = mel(rate / 2) * knot / (bands + 1) end
    for band = 1, bands do
        local left, peak, right = knots[band - 1], knots[band], knots[band + 1]
        local weights = {}
        for bin = 0, fft_size / 2 do
            local center = mel(bin * rate / fft_size)
            weights[bin + 1] = math.max(0, math.min((center - left) / (peak - left), (right - center) / (right - peak)))
        end
        filters[band] = weights
    end

    local last_start = math.max(1, #samples - frame_size + 1)
    local values, frames = {}, 0
    for start = 1, last_start, hop do
        local power = {}
        for bin, real in ipairs(cosine) do
            local imaginary = sine[bin]
            local re, im = 0, 0
            for tap = 1, math.min(frame_size, #samples - start + 1) do
                local sample = samples[start + tap - 1]
                re, im = re + sample * real[tap], im + sample * imaginary[tap]
            end
            power[bin] = (re * re + im * im) / fft_size
        end
        for _, weights in ipairs(filters) do
            local energy = 0
            for bin, weight in ipairs(weights) do energy = energy + weight * power[bin] end
            values[#values + 1] = math.log(math.max(1e-10, energy))
        end
        frames = frames + 1
    end
    return values, frames
end

-- Use centered differences to compute variance, independently of the cache
-- writer's sum-of-squares formula.
local function normalize(values, frames)
    local normalized = {}
    for band = 1, bands do
        local sum, squared = 0, 0
        for i = band, #values, bands do sum = sum + values[i] end
        local mean = sum / frames
        for i = band, #values, bands do squared = squared + (values[i] - mean) ^ 2 end
        local deviation = math.sqrt(math.max(squared / frames, 1e-4))
        for i = band, #values, bands do normalized[i] = (values[i] - mean) / deviation end
    end
    return normalized
end

local function cached_features(path, utterance)
    local dataset = speech.open(path, "cpu")
    local features, length
    for batch, _, lengths, records in dataset.batches(1) do
        if records[1].id == utterance then
            features, length = batch, lengths[1]
            break
        end
    end
    dataset.close()
    assert(features and features:shape()[3] == bands, "fixture is missing the expected feature record")
    local flat = {}
    for frame = 1, length do
        for band = 1, bands do flat[#flat + 1] = features:get(1, frame, band) end
    end
    return flat, length
end

local function compare(label, actual, expected, tolerance)
    assert(#actual == #expected, label .. " count differs")
    local max, worst = 0, 1
    for i, value in ipairs(expected) do
        local delta = math.abs(actual[i] - value)
        assert(delta < math.huge, label .. " has a non-finite error at element " .. i)
        if delta > max then max, worst = delta, i end
    end
    print(("%s | %d values | max abs %.9g at element %d"):format(label, #expected, max, worst))
    assert(max <= tolerance, label .. " exceeded tolerance")
end

assert(#arg == 4, "expected WAV_PATH PCM_PATH FEATURE_CACHE UTTERANCE_ID")
local samples, actual_rate = sm.data.wav.load(arg[1])
assert(actual_rate == rate, "WAV sample rate differs")
local pcm = reference_pcm(arg[2])
compare("WAV samples vs FFmpeg PCM", samples, pcm, 0)
local expected, frames = reference_log_mel(pcm)
local actual, actual_frames = sm.data.log_mel(rate, frame_size, hop, bands)(samples)
local cached, cache_frames = cached_features(arg[3], arg[4])
assert(actual_frames == frames and cache_frames == frames, "feature frame count differs")
print(("%s | %d Hz | %d frames | %d mel bands"):format(arg[4], rate, frames, bands))
compare("Log-mel vs direct DFT", actual, expected, 1e-8)
compare("Cached normalized log-mel vs reference", cached, normalize(expected, frames), 1e-6)
print("PASS WAV decoding, log-mel extraction, and cached normalization")
