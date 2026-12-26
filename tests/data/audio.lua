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
local fmt_stereo = le16(1) .. le16(2) .. le32(16000) .. le32(64000) .. le16(4) .. le16(16)
local stereo_body = "WAVE" .. chunk("fmt ", fmt_stereo)
    .. chunk("data", le16(32768) .. le16(0) .. le16(16384) .. le16(16384))
local stereo_file = "RIFF" .. le32(#stereo_body) .. stereo_body
local stereo_audio, stereo_rate, stereo_channels = sm.data.wav.decode(stereo_file)
assert(stereo_rate == 16000 and stereo_channels == 2 and #stereo_audio == 4
    and stereo_audio[1] == -1 and stereo_audio[2] == 0 and stereo_audio[3] == 0.5 and stereo_audio[4] == 0.5)
local stereo_info = sm.data.wav.info(stereo_file)
assert(stereo_info.channels == 2 and stereo_info.frames == 2 and stereo_info.data_bytes == 8)
local stereo_encoded = sm.data.wav.encode({ 0, 0.5, -0.5, -1 }, 8000, { channels = 2 })
local stereo_values, stereo_decoded_rate, stereo_decoded_channels = sm.data.wav.decode(stereo_encoded)
assert(stereo_decoded_rate == 8000 and stereo_decoded_channels == 2 and #stereo_values == 4
    and stereo_values[1] == 0 and stereo_values[2] == 0.5 and stereo_values[3] == -0.5 and stereo_values[4] == -1)
local stereo_encoded_info = sm.data.wav.info(stereo_encoded)
assert(stereo_encoded_info.channels == 2 and stereo_encoded_info.frames == 2
    and stereo_encoded_info.data_bytes == 8)
for _, bits in ipairs({ 8, 16, 24, 32 }) do
    local raw = sm.data.wav.encode({ 0, 0.5, -0.5, -1 }, 8000, { bits = bits, channels = 2 })
    local values, decoded_rate, channels = sm.data.wav.decode(raw)
    assert(decoded_rate == 8000 and channels == 2 and #values == 4
        and values[1] == 0 and values[2] == 0.5 and values[3] == -0.5 and values[4] == -1,
        "multichannel WAV encode/decode bits " .. bits)
    local info = sm.data.wav.info(raw)
    assert(info.channels == 2 and info.frames == 2 and info.data_bytes == 4 * bits / 8)
end
check.fails("WAV channels must be a positive integer up to 65535", function()
    sm.data.wav.encode({ 0, 0 }, 8000, { channels = 0 })
end)
check.fails("WAV channels must be a positive integer up to 65535", function()
    sm.data.wav.encode({ 0, 0 }, 8000, { channels = 1.5 })
end)
check.fails("WAV sample count must be a multiple of channels", function()
    sm.data.wav.encode({ 0, 0, 0 }, 8000, { channels = 2 })
end)
check.fails("WAV block alignment exceeds the format limit", function()
    sm.data.wav.encode({}, 8000, { bits = 16, channels = 40000 })
end)
check.fails("WAV byte rate exceeds the 32-bit limit", function()
    sm.data.wav.encode({}, 2147483647, { channels = 2 })
end)

local encoded = sm.data.wav.encode({ 0, 0.5, -0.5, -1, 1 }, 8000)
local roundtrip, roundtrip_rate = sm.data.wav.decode(encoded)
assert(roundtrip_rate == 8000 and #roundtrip == 5)
assert(roundtrip[1] == 0 and roundtrip[2] == 0.5 and roundtrip[3] == -0.5
    and roundtrip[4] == -1 and roundtrip[5] == 32767 / 32768)
check.fails("dense array", function() sm.data.wav.encode({ [2] = 0 }, 8000) end)
check.fails("finite numbers", function() sm.data.wav.encode({ 0 / 0 }, 8000) end)
check.fails("sample_rate", function() sm.data.wav.encode({ 0 }, 0) end)

local fmt8 = le16(1) .. le16(1) .. le32(8000) .. le32(8000) .. le16(1) .. le16(8)
local wave8 = "RIFF" .. le32(#("WAVE" .. chunk("fmt ", fmt8) .. chunk("data", string.char(0, 128, 255))))
    .. "WAVE" .. chunk("fmt ", fmt8) .. chunk("data", string.char(0, 128, 255))
local samples8, rate8 = sm.data.wav.decode(wave8)
assert(rate8 == 8000 and #samples8 == 3 and samples8[1] == -1 and samples8[2] == 0
    and samples8[3] == 127 / 128)

local fmt24 = le16(1) .. le16(1) .. le32(8000) .. le32(24000) .. le16(3) .. le16(24)
local data24 = string.char(0, 0, 128, 0, 0, 0, 255, 255, 127, 1, 0, 0)
local wave24 = "RIFF" .. le32(#("WAVE" .. chunk("fmt ", fmt24) .. chunk("data", data24)))
    .. "WAVE" .. chunk("fmt ", fmt24) .. chunk("data", data24)
local samples24, rate24 = sm.data.wav.decode(wave24)
assert(rate24 == 8000 and #samples24 == 4 and samples24[1] == -1 and samples24[2] == 0
    and samples24[3] == 8388607 / 8388608 and samples24[4] == 1 / 8388608)

for _, bits in ipairs({ 8, 24, 32 }) do
    local raw = sm.data.wav.encode({ 0, 0.25, -0.5, -1, 2.5 }, 8000, { bits = bits })
    local values, decoded_rate = sm.data.wav.decode(raw)
    assert(decoded_rate == 8000 and #values == 5 and values[1] == 0 and values[2] == 0.25
        and values[3] == -0.5 and values[4] == -1, "WAV encode/decode bits " .. bits)
    local info = sm.data.wav.info(raw)
    assert(info.sample_rate == 8000 and info.bits == bits and info.channels == 1
        and info.frames == 5 and info.format == (bits == 32 and "float" or "pcm"))
    if bits == 32 then assert(values[5] == 2.5) else assert(info.data_bytes == 5 * bits / 8) end
end
local fmt32pcm = le16(1) .. le16(1) .. le32(8000) .. le32(32000) .. le16(4) .. le16(32)
local data32pcm = string.char(0, 0, 0, 128, 0, 0, 0, 0, 255, 255, 255, 127, 1, 0, 0, 0)
local wave32pcm = "RIFF" .. le32(#("WAVE" .. chunk("fmt ", fmt32pcm) .. chunk("data", data32pcm)))
    .. "WAVE" .. chunk("fmt ", fmt32pcm) .. chunk("data", data32pcm)
local samples32pcm, rate32pcm = sm.data.wav.decode(wave32pcm)
assert(rate32pcm == 8000 and #samples32pcm == 4 and samples32pcm[1] == -1 and samples32pcm[2] == 0
    and samples32pcm[3] == 2147483647 / 2147483648 and samples32pcm[4] == 1 / 2147483648)
local encoded32pcm = sm.data.wav.encode({ 0, 0.25, -0.5, -1, 2.5 }, 8000, { bits = 32, format = "pcm" })
local values32pcm, decoded32pcm_rate = sm.data.wav.decode(encoded32pcm)
assert(decoded32pcm_rate == 8000 and #values32pcm == 5 and values32pcm[1] == 0 and values32pcm[2] == 0.25
    and values32pcm[3] == -0.5 and values32pcm[4] == -1 and values32pcm[5] == 2147483647 / 2147483648)
local info32pcm = sm.data.wav.info(encoded32pcm)
assert(info32pcm.bits == 32 and info32pcm.format == "pcm" and info32pcm.frames == 5 and info32pcm.data_bytes == 20)
assert(sm.data.wav.encode({ 0 }, 8000, { bits = 32, format = "float" }) == sm.data.wav.encode({ 0 }, 8000, { bits = 32 }))
check.fails("WAV format must be 'pcm' or 'float'", function()
    sm.data.wav.encode({ 0 }, 8000, { bits = 16, format = "mulaw" })
end)
check.fails("WAV float format requires 32 bits", function()
    sm.data.wav.encode({ 0 }, 8000, { bits = 24, format = "float" })
end)
local fixture_info = sm.data.wav.info(file)
assert(fixture_info.sample_rate == 16000 and fixture_info.bits == 16 and fixture_info.format == "pcm"
    and fixture_info.frames == 3 and fixture_info.channels == 1)
check.fails("expected a RIFF/WAVE file", function() sm.data.wav.info("invalid") end)
check.fails("WAV bits must be 8, 16, 24, or 32", function()
    sm.data.wav.encode({ 0 }, 8000, { bits = 12 })
end)
check.fails("unknown wav.encode option", function()
    sm.data.wav.encode({ 0 }, 8000, { extra = true })
end)

local base = os.tmpname()
os.remove(base)
local path = base .. ".wav"
local ok, failure = pcall(function()
    local destination = sm.data.wav.save(path, { 0, 0.25, -0.5 }, 16000)
    assert(destination:match("%.wav$"))
    local saved, saved_rate = sm.data.wav.load(path)
    assert(saved_rate == 16000 and #saved == 3 and saved[1] == 0 and saved[2] == 0.25 and saved[3] == -0.5)
    check.fails("already exists", function() sm.data.wav.save(path, { 1 }, 16000) end)
    sm.data.wav.save(path, { -1 }, 8000, { overwrite = true })
    local replaced, replaced_rate = sm.data.wav.load(path)
    assert(replaced_rate == 8000 and #replaced == 1 and replaced[1] == -1)
    sm.data.wav.save(path, { 0.25, -1 }, 8000, { overwrite = true, bits = 24 })
    local bits24, bits24_rate = sm.data.wav.load(path)
    assert(bits24_rate == 8000 and #bits24 == 2 and bits24[1] == 0.25 and bits24[2] == -1)
    local existing24 = sm.data.wav.encode({ 0.25, -1 }, 8000, { bits = 24 })
    sm.data.wav.save(path, { 0.5, -0.5 }, 8000, { overwrite = true, bits = 32, format = "pcm" })
    local saved32pcm, saved32pcm_rate = sm.data.wav.load(path)
    assert(saved32pcm_rate == 8000 and #saved32pcm == 2 and saved32pcm[1] == 0.5 and saved32pcm[2] == -0.5)
    local existing32pcm = sm.data.wav.encode({ 0.5, -0.5 }, 8000, { bits = 32, format = "pcm" })
    local check_file = assert(io.open(path, "rb"))
    assert(check_file:read("*a") == existing32pcm)
    check_file:close()
    sm.data.wav.save(path, { 0.25, -1 }, 8000, { overwrite = true, bits = 24 })
    check.fails("WAV bits must be 8, 16, 24, or 32", function()
        sm.data.wav.save(path, { 0 }, 8000, { overwrite = true, bits = 12 })
    end)
    local file24 = assert(io.open(path, "rb"))
    assert(file24:read("*a") == existing24)
    file24:close()
    check.fails("finite numbers", function()
        sm.data.wav.save(path, { 0 / 0 }, 8000, { overwrite = true })
    end)
    local file = assert(io.open(path, "rb"))
    local preserved = file:read("*a")
    file:close()
    assert(preserved == existing24)
    check.fails("unknown wav.save option", function()
        sm.data.wav.save(path, { 0 }, 8000, { extra = true })
    end)
    sm.data.wav.save(path, { 0.25, -0.25, 0.5, -0.5 }, 8000,
        { overwrite = true, bits = 16, channels = 2 })
    local saved_stereo, saved_stereo_rate, saved_stereo_channels = sm.data.wav.load(path)
    assert(saved_stereo_rate == 8000 and saved_stereo_channels == 2 and #saved_stereo == 4
        and saved_stereo[1] == 0.25 and saved_stereo[2] == -0.25
        and saved_stereo[3] == 0.5 and saved_stereo[4] == -0.5)
end)
os.remove(path)
if not ok then error(failure, 0) end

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
local custom_mel = sm.data.log_mel(16000, 400, 160, 24,
    { fmin = 500, fmax = 5000, power = 1, amin = 1e-6 })
local custom_silence, custom_frames = custom_mel({}, 16000)
assert(custom_frames == 98 and #custom_silence == 98 * 24)
assert(custom_silence[1] == math.log(1e-6))
local tone_bands = custom_mel((function()
    local tone = {}
    for i = 1, 400 do tone[i] = math.sin(2 * math.pi * 3000 * (i - 1) / 16000) end
    return tone
end)())
assert(#tone_bands == 24)
local custom_peak = 1
for i = 2, 24 do if tone_bands[i] > tone_bands[custom_peak] then custom_peak = i end end
assert(custom_peak > 1)
check.fails("log_mel options must be a table", function()
    sm.data.log_mel(16000, 400, 160, 24, 1)
end)
check.fails("unknown log_mel option", function()
    sm.data.log_mel(16000, 400, 160, 24, { extra = true })
end)
check.fails("0 <= fmin < fmax <= Nyquist", function()
    sm.data.log_mel(16000, 400, 160, 24, { fmin = 9000, fmax = 8000 })
end)
check.fails("power must be positive", function()
    sm.data.log_mel(16000, 400, 160, 24, { power = 0 })
end)
check.fails("amin must be positive", function()
    sm.data.log_mel(16000, 400, 160, 24, { amin = 0 })
end)
do
    local stereo_log_mel = sm.data.log_mel(16000, 400, 160, 24, { channels = 2 })
    local mono_log_mel = sm.data.log_mel(16000, 400, 160, 24)
    local interleaved = {}
    local frame_total = 800
    for frame = 0, frame_total - 1 do
        local t = frame / 16000
        interleaved[#interleaved + 1] = 0.5 * math.sin(2 * math.pi * 3000 * t)
        interleaved[#interleaved + 1] = 0.5 * math.sin(2 * math.pi * 1000 * t)
    end
    local stereo_values, stereo_frames = stereo_log_mel(interleaved)
    local mixed = {}
    for frame = 0, frame_total - 1 do
        mixed[frame + 1] = (interleaved[frame * 2 + 1] + interleaved[frame * 2 + 2]) / 2
    end
    local mono_values, mono_frames = mono_log_mel(mixed)
    assert(stereo_frames == mono_frames and stereo_frames == 3)
    assert(#stereo_values == #mono_values)
    for index = 1, #mono_values do
        assert(math.abs(stereo_values[index] - mono_values[index]) <= 1e-12,
            "stereo log-mel should average interleaved channels")
    end
    local explicit_values = stereo_log_mel(interleaved, #interleaved)
    for index = 1, #mono_values do
        assert(math.abs(explicit_values[index] - mono_values[index]) <= 1e-12)
    end
    check.fails("log_mel channels must be a positive integer up to 65535", function()
        sm.data.log_mel(16000, 400, 160, 24, { channels = 0 })
    end)
    check.fails("log_mel channels must be a positive integer up to 65535", function()
        sm.data.log_mel(16000, 400, 160, 24, { channels = 1.5 })
    end)
    check.fails("log_mel sample_count must be a multiple of channels", function()
        stereo_log_mel(interleaved, #interleaved + 1)
    end)
end
print("PASS audio WAV 8/16/24/32-bit mono/multichannel encode/decode/info/save, log-mel options, and FFT")
