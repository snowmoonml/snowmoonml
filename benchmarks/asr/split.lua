-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local random = require("snowmoon.core.random")
local speech = require("examples.asr.librispeech_data")
local files = require("examples.training_checkpoint")

local source, train_path, dev_path = unpack(arg)
assert(source and train_path and dev_path and source ~= train_path and source ~= dev_path and train_path ~= dev_path,
    "expected distinct source, training, and development paths")
local seed = 9137

files.with_file(source, "rb", function(input)
    local size = assert(input:seek("end"))
    assert(input:seek("set", 0))
    local header = input:read("*l")
    assert(header == "SNOWMOON ASR LOGMEL F32LE V1", "invalid LibriSpeech feature cache")
    local entries, speakers, seen = {}, {}, {}
    for line in input:lines() do
        local speaker, frames = line:match("^(%d+)%-%d+%-%d+\t(%d+)\t.+$")
        frames = tonumber(frames)
        assert(speaker and frames and frames > 0, "invalid cache entry")
        local offset, bytes = assert(input:seek()), frames * speech.bands * ffi.sizeof("float")
        assert(offset + bytes <= size and input:seek("cur", bytes), "truncated cache entry")
        entries[#entries + 1] = { header = line, speaker = speaker, offset = offset, bytes = bytes }
        if not seen[speaker] then speakers[#speakers + 1], seen[speaker] = speaker, true end
    end
    local dev_count = math.floor(#speakers / 5 + 0.5)
    assert(dev_count > 0 and dev_count < #speakers, "need speakers for both splits")

    local function speaker_order(a, b) return tonumber(a) < tonumber(b) end
    table.sort(speakers, speaker_order)
    local draw = random(seed)
    for i = #speakers, 2, -1 do
        local j = 1 + math.floor(draw() * i)
        speakers[i], speakers[j] = speakers[j], speakers[i]
    end
    local held_out, ids = {}, {}
    for i = 1, dev_count do held_out[speakers[i]], ids[i] = true, speakers[i] end
    table.sort(ids, speaker_order)

    files.with_file(train_path, "wb", function(train)
        files.with_file(dev_path, "wb", function(dev)
            assert(train:write(header, "\n"))
            assert(dev:write(header, "\n"))
            local dev_rows = 0
            for _, entry in ipairs(entries) do
                assert(input:seek("set", entry.offset))
                local data = assert(input:read(entry.bytes))
                assert(#data == entry.bytes, "truncated features")
                local output = held_out[entry.speaker] and dev or train
                assert(output:write(entry.header, "\n", data))
                if output == dev then dev_rows = dev_rows + 1 end
            end
            print(("seed %d | train %d speakers, %d utterances | dev %d speakers, %d utterances")
                :format(seed, #speakers - dev_count, #entries - dev_rows, dev_count, dev_rows))
        end)
    end)
    print("Development speaker IDs " .. table.concat(ids, ", "))
end)
