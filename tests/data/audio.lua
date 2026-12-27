-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local fft = require("snowmoon.data.fft")
local ffi = require("ffi")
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
check.fails("WAV float format requires 32 or 64 bits", function()
    sm.data.wav.encode({ 0 }, 8000, { bits = 24, format = "float" })
end)
local function extensible_guid(tag)
    return le16(tag) .. "\0\0\0\0\16\0\128\0\0\170\0\56\155\113"
end
local function extensible_fmt(tag, channels, rate, bits)
    local block = channels * bits / 8
    return le16(0xFFFE) .. le16(channels) .. le32(rate) .. le32(rate * block)
        .. le16(block) .. le16(bits) .. le16(22) .. le16(bits) .. le32(3) .. extensible_guid(tag)
end
local ext_pcm_fmt = extensible_fmt(1, 1, 8000, 16)
local ext_pcm_body = "WAVE" .. chunk("fmt ", ext_pcm_fmt)
    .. chunk("data", le16(32768) .. le16(0) .. le16(16384))
local ext_pcm_file = "RIFF" .. le32(#ext_pcm_body) .. ext_pcm_body
local ext_pcm, ext_rate, ext_channels = sm.data.wav.decode(ext_pcm_file)
assert(ext_rate == 8000 and ext_channels == 1 and #ext_pcm == 3
    and ext_pcm[1] == -1 and ext_pcm[2] == 0 and ext_pcm[3] == 0.5)
local ext_pcm_info = sm.data.wav.info(ext_pcm_file)
assert(ext_pcm_info.bits == 16 and ext_pcm_info.format == "pcm" and ext_pcm_info.channels == 1
    and ext_pcm_info.frames == 3 and ext_pcm_info.data_bytes == 6)
local ext_float_bytes = ffi.new("float[1]", -0.5)
local ext_float_fmt = extensible_fmt(3, 1, 8000, 32)
local ext_float_body = "WAVE" .. chunk("fmt ", ext_float_fmt)
    .. chunk("data", ffi.string(ext_float_bytes, 4))
local ext_float_file = "RIFF" .. le32(#ext_float_body) .. ext_float_body
local ext_float, ext_float_rate = sm.data.wav.decode(ext_float_file)
assert(ext_float_rate == 8000 and #ext_float == 1 and ext_float[1] == -0.5)
local ext_float_info = sm.data.wav.info(ext_float_file)
assert(ext_float_info.bits == 32 and ext_float_info.format == "float" and ext_float_info.frames == 1)
local bad_guid_fmt = le16(0xFFFE) .. le16(1) .. le32(8000) .. le32(16000) .. le16(2) .. le16(16)
    .. le16(22) .. le16(16) .. le32(3) .. string.rep("\0", 16)
local bad_guid_body = "WAVE" .. chunk("fmt ", bad_guid_fmt) .. chunk("data", le16(0))
local bad_guid_file = "RIFF" .. le32(#bad_guid_body) .. bad_guid_body
check.fails("unsupported WAVE_FORMAT_EXTENSIBLE subformat", function() sm.data.wav.decode(bad_guid_file) end)
local short_ext_fmt = le16(0xFFFE) .. le16(1) .. le32(8000) .. le32(16000) .. le16(2) .. le16(16)
local short_ext_body = "WAVE" .. chunk("fmt ", short_ext_fmt) .. chunk("data", le16(0))
local short_ext_file = "RIFF" .. le32(#short_ext_body) .. short_ext_body
check.fails("invalid WAVE_FORMAT_EXTENSIBLE fmt chunk", function() sm.data.wav.decode(short_ext_file) end)
local float64_encoded = sm.data.wav.encode({ 0, 0.25, -0.5, -1, 2.5 }, 8000, { bits = 64 })
local float64_values, float64_rate = sm.data.wav.decode(float64_encoded)
assert(float64_rate == 8000 and #float64_values == 5 and float64_values[1] == 0
    and float64_values[2] == 0.25 and float64_values[3] == -0.5
    and float64_values[4] == -1 and float64_values[5] == 2.5)
local float64_info = sm.data.wav.info(float64_encoded)
assert(float64_info.bits == 64 and float64_info.format == "float"
    and float64_info.frames == 5 and float64_info.data_bytes == 40)
check.fails("WAV PCM format requires 8, 16, 24, or 32 bits", function()
    sm.data.wav.encode({ 0 }, 8000, { bits = 64, format = "pcm" })
end)
for _, case in ipairs({
    { bits = 16, format = "pcm", channels = 1 },
    { bits = 24, format = "pcm", channels = 2 },
    { bits = 32, format = "pcm", channels = 1 },
    { bits = 32, format = "float", channels = 1 },
    { bits = 64, format = "float", channels = 2 },
}) do
    local count = case.channels * 2
    local values = {}
    for index = 1, count do values[index] = (index - 1) / math.max(1, count - 1) * 0.5 end
    local encoded_ext = sm.data.wav.encode(values, 8000,
        { bits = case.bits, format = case.format, channels = case.channels, extensible = true })
    local fmt_position = assert(encoded_ext:find("fmt ", 1, true))
    assert(encoded_ext:sub(fmt_position + 8, fmt_position + 9) == "\254\255",
        "extensible WAV output lacks 0xFFFE format tag")
    assert(encoded_ext:sub(fmt_position + 4, fmt_position + 7) == "\40\0\0\0",
        "extensible WAV fmt chunk size mismatch")
    local decoded_ext, rate_ext, channels_ext = sm.data.wav.decode(encoded_ext)
    assert(rate_ext == 8000 and channels_ext == case.channels and #decoded_ext == count)
    for index = 1, count do assert(math.abs(decoded_ext[index] - values[index]) < 1e-3) end
    local info_ext = sm.data.wav.info(encoded_ext)
    assert(info_ext.bits == case.bits and info_ext.format == case.format
        and info_ext.channels == case.channels and info_ext.frames == 2
        and info_ext.extensible == true and info_ext.valid_bits == case.bits and info_ext.channel_mask == 0)
end
local masked_ext = sm.data.wav.encode({ 0, 0, 0.5, 0.5 }, 8000,
    { bits = 16, channels = 2, extensible = true, valid_bits = 12, channel_mask = 3 })
local masked_info = sm.data.wav.info(masked_ext)
assert(masked_info.extensible and masked_info.valid_bits == 12 and masked_info.channel_mask == 3
    and masked_info.channels == 2 and masked_info.frames == 2)
local reduced_pcm = sm.data.wav.encode({ 0.5001, -0.5001, 1 }, 8000,
    { bits = 16, extensible = true, valid_bits = 12 })
assert(reduced_pcm:sub(-6) == string.char(0, 64, 0, 192, 240, 127),
    "extensible PCM must left-align the quantized samples")
local reduced_samples = sm.data.wav.decode(reduced_pcm)
assert(reduced_samples[1] == 0.5 and reduced_samples[2] == -0.5 and reduced_samples[3] == 2047 / 2048)
check.fails("invalid WAVE_FORMAT_EXTENSIBLE fmt chunk", function()
    sm.data.wav.info(reduced_pcm:sub(1, 36) .. string.char(23, 0) .. reduced_pcm:sub(39))
end)
check.fails("WAV float valid_bits must equal bits", function()
    sm.data.wav.encode({ 1 }, 8000, { bits = 32, extensible = true, valid_bits = 24 })
end)
local plain_info = sm.data.wav.info(sm.data.wav.encode({ 0 }, 8000))
assert(plain_info.extensible == false and plain_info.valid_bits == 16 and plain_info.channel_mask == 0)
check.fails("valid_bits and channel_mask require extensible=true", function()
    sm.data.wav.encode({ 0 }, 8000, { channel_mask = 1 })
end)
check.fails("wav.encode channel_mask must be a 32-bit", function()
    sm.data.wav.encode({ 0 }, 8000, { extensible = true, channel_mask = -1 })
end)
check.fails("wav.encode valid_bits must be a positive", function()
    sm.data.wav.encode({ 0 }, 8000, { extensible = true, bits = 16, valid_bits = 17 })
end)
check.fails("wav.encode extensible must be a boolean", function()
    sm.data.wav.encode({ 0 }, 8000, { extensible = 1 })
end)
check.fails("unknown wav.save option", function()
    sm.data.wav.save(path, { 0 }, 8000, { extensible = 1 })
end)
local fact_encoded = sm.data.wav.encode({ 0.25, -0.5 }, 8000, { bits = 32, format = "float", fact = true })
assert(fact_encoded:find("fact", 1, true) ~= nil)
local fact_samples, fact_rate = sm.data.wav.decode(fact_encoded)
assert(fact_rate == 8000 and #fact_samples == 2 and fact_samples[1] == 0.25 and fact_samples[2] == -0.5)
assert(sm.data.wav.info(fact_encoded).fact_frames == 2)
local empty_fact = sm.data.wav.encode({}, 8000, { bits = 32, fact = true })
assert(sm.data.wav.info(empty_fact).fact_frames == 0)
local fact_offset = assert(empty_fact:find("fact", 1, true))
local duplicate_fact = empty_fact:sub(1, fact_offset + 11) .. empty_fact:sub(fact_offset)
duplicate_fact = duplicate_fact:sub(1, 4) .. string.char(#duplicate_fact - 8, 0, 0, 0) .. duplicate_fact:sub(9)
check.fails("invalid WAV fact chunk", function() sm.data.wav.info(duplicate_fact) end)
check.fails("fact chunk requires float format", function()
    sm.data.wav.encode({ 0 }, 8000, { bits = 16, fact = true })
end)
check.fails("wav.encode fact must be a boolean", function()
    sm.data.wav.encode({ 0 }, 8000, { bits = 32, fact = 1 })
end)
local fixture_info = sm.data.wav.info(file)
assert(fixture_info.sample_rate == 16000 and fixture_info.bits == 16 and fixture_info.format == "pcm"
    and fixture_info.frames == 3 and fixture_info.channels == 1)
check.fails("expected a RIFF/WAVE file", function() sm.data.wav.info("invalid") end)
check.fails("WAV bits must be 8, 16, 24, 32, or 64", function()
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
    check.fails("WAV bits must be 8, 16, 24, 32, or 64", function()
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
print("PASS audio WAV 8/16/24/32-bit PCM, 32/64-bit float, WAVE_FORMAT_EXTENSIBLE, multichannel encode/decode/info/save, log-mel options, and FFT")
