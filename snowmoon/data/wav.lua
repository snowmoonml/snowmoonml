-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local checkpoint_file = require("snowmoon.core.checkpoint_file")
local ffi = require("ffi")
local replay = require("snowmoon.core.replay")

local wav = {}

local function uint16(bytes, at)
    local low, high = bytes:byte(at, at + 1)
    return low + high * 256
end

local function uint32(bytes, at)
    return uint16(bytes, at) + uint16(bytes, at + 2) * 65536
end

local function parse_header(bytes)
    assert(type(bytes) == "string" and #bytes >= 12 and bytes:sub(1, 4) == "RIFF"
        and bytes:sub(9, 12) == "WAVE", "expected a RIFF/WAVE file")
    local limit = uint32(bytes, 5) + 8
    assert(limit >= 12 and limit <= #bytes, "invalid RIFF size")
    local sample_rate, data_start, data_size, bits, bytes_per_sample, audio_format, channel_count
    local position = 13
    while position <= limit do
        assert(position + 7 <= limit, "truncated WAV chunk header")
        local name, size = bytes:sub(position, position + 3), uint32(bytes, position + 4)
        local content = position + 8
        position = content + size + size % 2
        assert(position - 1 <= limit, "truncated WAV chunk")
        if name == "fmt " then
            assert(size >= 16 and not sample_rate, "invalid WAV format chunk")
            audio_format = uint16(bytes, content)
            local channels, sample_bits = uint16(bytes, content + 2), uint16(bytes, content + 14)
            local pcm = audio_format == 1 and (sample_bits == 8 or sample_bits == 16 or sample_bits == 24 or sample_bits == 32)
            local float = audio_format == 3 and sample_bits == 32
            assert(channels >= 1 and (pcm or float),
                "expected 16-bit PCM (or 8/24/32-bit PCM or 32-bit float) WAV with positive channels")
            bits, bytes_per_sample, channel_count = sample_bits, sample_bits / 8, channels
            sample_rate = uint32(bytes, content + 4)
            assert(sample_rate > 0 and uint32(bytes, content + 8) == sample_rate * bytes_per_sample * channels
                and uint16(bytes, content + 12) == bytes_per_sample * channels, "invalid WAV sample format")
        elseif name == "data" then
            assert(not data_start, "invalid WAV data chunk")
            data_start, data_size = content, size
        end
    end
    assert(sample_rate and data_start, "WAV is missing format or data")
    assert(data_size % (bytes_per_sample * channel_count) == 0, "invalid WAV data chunk")
    return sample_rate, data_start, data_size, bits, bytes_per_sample, audio_format, channel_count
end

function wav.decode(bytes)
    local sample_rate, data_start, data_size, bits, bytes_per_sample, audio_format, channels = parse_header(bytes)
    local samples, count = {}, data_size / bytes_per_sample
    if bits == 8 then
        for index = 1, count do
            samples[index] = (bytes:byte(data_start + index - 1) - 128) / 128
        end
    elseif bits == 16 then
        for index = 1, count do
            local value = uint16(bytes, data_start + 2 * (index - 1))
            samples[index] = (value < 32768 and value or value - 65536) / 32768
        end
    elseif bits == 24 then
        for index = 1, count do
            local at = data_start + 3 * (index - 1)
            local b0, b1, b2 = bytes:byte(at, at + 2)
            local value = b0 + b1 * 256 + b2 * 65536
            if value >= 8388608 then value = value - 16777216 end
            samples[index] = value / 8388608
        end
    elseif audio_format == 1 then
        for index = 1, count do
            local value = uint32(bytes, data_start + 4 * (index - 1))
            if value >= 2147483648 then value = value - 4294967296 end
            samples[index] = value / 2147483648
        end
    else
        assert(ffi.abi("le"), "WAV float decoding requires a little-endian host")
        local scratch, raw = ffi.new("float[1]"), ffi.new("uint8_t[4]")
        for index = 1, count do
            local at = data_start + 4 * (index - 1)
            local b0, b1, b2, b3 = bytes:byte(at, at + 3)
            raw[0], raw[1], raw[2], raw[3] = b0, b1, b2, b3
            ffi.copy(scratch, raw, 4)
            samples[index] = tonumber(scratch[0])
        end
    end
    return samples, sample_rate, channels
end

function wav.info(bytes)
    local sample_rate, _, data_size, bits, bytes_per_sample, audio_format, channels = parse_header(bytes)
    return {
        sample_rate = sample_rate, bits = bits, format = audio_format == 3 and "float" or "pcm",
        channels = channels, frames = data_size / (bytes_per_sample * channels), data_bytes = data_size,
    }
end

local function bytes16(value)
    return string.char(value % 256, math.floor(value / 256) % 256)
end

local function bytes32(value)
    return bytes16(value % 65536) .. bytes16(math.floor(value / 65536) % 65536)
end

local function compact_sample(value, limit)
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
        "WAV samples must be finite numbers")
    local scaled = value * limit
    if scaled <= -limit then return -limit % (2 * limit) end
    if scaled >= limit then return (limit - 1) % (2 * limit) end
    local rounded = math.floor(scaled + 0.5)
    if rounded < -limit then rounded = -limit end
    if rounded > limit - 1 then rounded = limit - 1 end
    return rounded % (2 * limit)
end

function wav.encode(samples, sample_rate, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "wav.encode options must be a table")
    for key in pairs(options) do
        assert(key == "bits" or key == "format" or key == "channels",
            "unknown wav.encode option: " .. tostring(key))
    end
    local bits = options.bits == nil and 16 or options.bits
    assert(bits == 8 or bits == 16 or bits == 24 or bits == 32, "WAV bits must be 8, 16, 24, or 32")
    local format = options.format == nil and (bits == 32 and "float" or "pcm") or options.format
    assert(format == "pcm" or format == "float", "WAV format must be 'pcm' or 'float'")
    assert(format ~= "float" or bits == 32, "WAV float format requires 32 bits")
    local channels = options.channels == nil and 1 or options.channels
    assert(type(channels) == "number" and channels >= 1 and channels <= 65535
        and channels < 2^53 and channels % 1 == 0, "WAV channels must be a positive integer up to 65535")
    assert(type(samples) == "table", "WAV samples must be a dense array")
    local count = 0
    for key in pairs(samples) do
        assert(type(key) == "number" and key >= 1 and key <= #samples and key % 1 == 0,
            "WAV samples must be a dense array")
        count = count + 1
    end
    assert(count == #samples, "WAV samples must be a dense array")
    assert(count % channels == 0, "WAV sample count must be a multiple of channels")
    assert(type(sample_rate) == "number" and sample_rate >= 1 and sample_rate <= 2147483647
        and sample_rate % 1 == 0, "WAV sample_rate must be a positive exact integer")
    local bytes_per_sample = bits / 8
    assert(bytes_per_sample * channels <= 65535, "WAV block alignment exceeds the format limit")
    assert(sample_rate * bytes_per_sample * channels <= 0xFFFFFFFF, "WAV byte rate exceeds the 32-bit limit")
    assert(count <= math.floor((0xFFFFFFFF - 36) / bytes_per_sample), "WAV data exceeds the RIFF size limit")
    local limit = bits == 8 and 128 or (bits == 16 and 32768 or (bits == 24 and 8388608
        or (bits == 32 and format == "pcm" and 2147483648 or nil)))
    local data = {}
    local float_scratch
    if bits == 32 and format == "float" then
        assert(ffi.abi("le"), "WAV float encoding requires a little-endian host")
        float_scratch = ffi.new("float[1]")
    end
    for index = 1, count do
        if bits == 32 and format == "float" then
            local sample = samples[index]
            assert(type(sample) == "number" and sample == sample and math.abs(sample) < math.huge,
                "WAV samples must be finite numbers")
            float_scratch[0] = sample
            data[index] = ffi.string(float_scratch, 4)
        else
            local value = compact_sample(samples[index], limit)
            if bits == 8 then
                data[index] = string.char((value + 128) % 256)
            elseif bits == 16 then
                data[index] = bytes16(value)
            elseif bits == 24 then
                data[index] = string.char(value % 256, math.floor(value / 256) % 256,
                    math.floor(value / 65536) % 256)
            else
                data[index] = bytes32(value)
            end
        end
    end
    data = table.concat(data)
    local header = "fmt " .. bytes32(16) .. bytes16(format == "float" and 3 or 1) .. bytes16(channels)
        .. bytes32(sample_rate) .. bytes32(sample_rate * bytes_per_sample * channels)
        .. bytes16(bytes_per_sample * channels) .. bytes16(bits)
    local padding = #data % 2 == 1 and "\0" or ""
    local body = "WAVE" .. header .. "data" .. bytes32(#data) .. data .. padding
    return "RIFF" .. bytes32(#body) .. body
end

function wav.load(path)
    local file = assert(io.open(path, "rb"))
    local bytes, problem = file:read("*a")
    file:close()
    assert(bytes, problem)
    return wav.decode(bytes)
end

function wav.save(path, samples, sample_rate, options)
    capture.require_eager("writing a WAV file")
    replay.reject("writing a WAV file")
    if options == nil then options = {} end
    assert(type(options) == "table", "wav.save options must be a table")
    for key, value in pairs(options) do
        assert((key == "overwrite" and type(value) == "boolean")
            or key == "bits" or key == "format" or key == "channels",
            "unknown wav.save option: " .. tostring(key))
    end
    local encoded = wav.encode(samples, sample_rate, { bits = options.bits, format = options.format,
        channels = options.channels })
    local destination = checkpoint_file.destination(path)
    local overwrite = options.overwrite == true
    if not overwrite then checkpoint_file.require_new(destination) end
    checkpoint_file.atomic_write(destination, function(file)
        assert(file:write(encoded))
    end, overwrite, true)
    return destination
end

return wav
