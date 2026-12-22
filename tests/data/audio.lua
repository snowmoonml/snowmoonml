-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local fft = require("snowmoon.data.fft")
local sm = require("snowmoon")
local check = require("tests.check")

local function le16(value)
    return string.char(value % 256, math.floor(value / 256) % 256)
end

local function le32(value)
    return le16(value) .. le16(math.floor(value / 65536))
end

local function chunk(name, content)
    return name .. le32(#content) .. content .. (#content % 2 == 0 and "" or "\0")
end

local fmt = le16(1) .. le16(1) .. le32(16000) .. le32(32000) .. le16(2) .. le16(16)
local riff = "WAVE" .. chunk("JUNK", "x") .. chunk("data", le16(32768) .. le16(0) .. le16(32767))
    .. chunk("fmt ", fmt)
local file = "RIFF" .. le32(#riff) .. riff
local audio, rate = sm.data.wav.decode(file)
assert(rate == 16000 and #audio == 3 and audio[1] == -1 and audio[2] == 0 and audio[3] == 32767 / 32768)
check.fails("invalid RIFF size", function() sm.data.wav.decode(file:sub(1, -2)) end)
check.fails("expected a RIFF/WAVE file", function() sm.data.wav.decode("invalid") end)
local stereo = riff:sub(1, -17) .. le16(1) .. le16(2) .. fmt:sub(5)
check.fails("mono 16-bit PCM", function() sm.data.wav.decode("RIFF" .. le32(#stereo) .. stereo) end)

-- Compare all one-sided bins with the direct Fourier transform.
local samples = { 1, -2, 0.25, 3, 0.5, 2, -4, 0 }
local rectangle, real, imaginary = { 1, 1, 1, 1, 1, 1, 1, 1 }, {}, {}
fft(8)(samples, 1, rectangle, real, imaginary)
for k = 0, 4 do
    local re, im = 0, 0
    for i, sample in ipairs(samples) do
        local angle = -2 * math.pi * k * (i - 1) / 8
        re, im = re + sample * math.cos(angle), im + sample * math.sin(angle)
    end
    assert(math.abs(real[k + 1] - (re ^ 2 + im ^ 2) / 8) < 1e-10)
end

local log_mel = sm.data.log_mel(16000, 400, 160, 24)
local silence, frames = log_mel({}, 16000)
assert(frames == 98 and #silence == 98 * 24)
for _, energy in ipairs(silence) do assert(energy == math.log(1e-10)) end
local function peak(hz)
    local tone = {}
    for i = 1, 400 do tone[i] = math.sin(2 * math.pi * hz * (i - 1) / 16000) end
    local bands = log_mel(tone)
    local loudest = 1
    for i = 2, #bands do
        if bands[i] > bands[loudest] then loudest = i end
    end
    return loudest
end
assert(peak(500) < peak(3000))
