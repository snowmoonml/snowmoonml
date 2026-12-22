-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local wav = {}

local function uint16(bytes, at)
    local low, high = bytes:byte(at, at + 1)
    return low + high * 256
end

local function uint32(bytes, at)
    return uint16(bytes, at) + uint16(bytes, at + 2) * 65536
end

function wav.decode(bytes)
    assert(type(bytes) == "string" and #bytes >= 12 and bytes:sub(1, 4) == "RIFF"
        and bytes:sub(9, 12) == "WAVE", "expected a RIFF/WAVE file")
    local limit = uint32(bytes, 5) + 8
    assert(limit >= 12 and limit <= #bytes, "invalid RIFF size")
    local sample_rate, data_start, data_size
    local position = 13
    while position <= limit do
        assert(position + 7 <= limit, "truncated WAV chunk header")
        local name, size = bytes:sub(position, position + 3), uint32(bytes, position + 4)
        local content = position + 8
        position = content + size + size % 2
        assert(position - 1 <= limit, "truncated WAV chunk")
        if name == "fmt " then
            assert(size >= 16 and not sample_rate, "invalid WAV format chunk")
            assert(uint16(bytes, content) == 1 and uint16(bytes, content + 2) == 1
                and uint16(bytes, content + 14) == 16, "expected mono 16-bit PCM WAV")
            sample_rate = uint32(bytes, content + 4)
            assert(sample_rate > 0 and uint32(bytes, content + 8) == sample_rate * 2
                and uint16(bytes, content + 12) == 2, "invalid WAV sample format")
        elseif name == "data" then
            assert(not data_start and size % 2 == 0, "invalid WAV data chunk")
            data_start, data_size = content, size
        end
    end
    assert(sample_rate and data_start, "WAV is missing format or data")

    local samples = {}
    for index = 1, data_size / 2 do
        local value = uint16(bytes, data_start + 2 * (index - 1))
        samples[index] = (value < 32768 and value or value - 65536) / 32768
    end
    return samples, sample_rate
end

function wav.load(path)
    local file = assert(io.open(path, "rb"))
    local bytes, problem = file:read("*a")
    file:close()
    assert(bytes, problem)
    return wav.decode(bytes)
end

return wav
