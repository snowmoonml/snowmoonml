-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local random = require("snowmoon.core.random")

local speech = { bands = 40, blank = 1, alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ' " }
speech.classes = #speech.alphabet + 1
local header = "SNOWMOON ASR LOGMEL F32LE V1\n"
local rate, frame_size, hop = 16000, 400, 160
local float_bytes = ffi.sizeof("float")

local function quote(path)
    assert(not path:find("[\r\n]"), "audio paths cannot contain line breaks")
    return "'" .. path:gsub("'", "'\\''") .. "'"
end

local function labels(text)
    local output = {}
    for i = 1, #text do
        local place = assert(speech.alphabet:find(text:sub(i, i), 1, true), "unsupported transcript character")
        output[i] = place + 1
    end
    return output
end

function speech.text(tokens)
    local letters = {}
    for i, token in ipairs(tokens) do letters[i] = speech.alphabet:sub(token - 1, token - 1) end
    return (table.concat(letters):gsub("%s+", " "):gsub("^ ", ""):gsub(" $", ""))
end

local function read_manifest(root)
    assert(root:sub(1, 1) == "/", "expected an absolute LibriSpeech directory")
    local files = assert(io.popen("find " .. quote(root) .. " -type f -name '*.trans.txt'", "r"))
    local paths = {}
    for path in files:lines() do paths[#paths + 1] = path end
    assert(files:close() and #paths > 0, "LibriSpeech transcripts were not found in " .. root)
    table.sort(paths)
    local records, seen = {}, {}
    for _, path in ipairs(paths) do
        local directory = assert(path:match("^(.*)/[^/]+$"))
        for line in io.lines(path) do
            local id, text = line:match("^(%d+%-%d+%-%d+)%s+(.+)$")
            assert(id and not seen[id], "invalid or repeated LibriSpeech transcript in " .. path)
            text = text:upper():gsub("%s+", " "):gsub(" $", "")
            assert(not text:find("[^A-Z' ]"), "unsupported LibriSpeech transcript in " .. id)
            records[#records + 1] = { id = id, text = text, path = directory .. "/" .. id .. ".flac" }
            seen[id] = true
        end
    end
    assert(#records > 0, "empty LibriSpeech split")
    return records
end

local function flac_samples(path)
    local file = assert(io.open(path, "rb"))
    local info = file:read(42)
    file:close()
    assert(info and #info == 42 and info:sub(1, 4) == "fLaC" and info:byte(5) % 128 == 0
        and info:sub(6, 8) == string.char(0, 0, 34), "invalid FLAC stream information in " .. path)
    local a, b, c, d, e, f, g, h = info:byte(19, 26)
    local sample_rate = a * 4096 + b * 16 + math.floor(c / 16)
    local channels = math.floor(c / 2) % 8 + 1
    local bits = (c % 2) * 16 + math.floor(d / 16) + 1
    local count = ((((d % 16) * 256 + e) * 256 + f) * 256 + g) * 256 + h
    assert(sample_rate == rate and channels == 1 and bits == 16 and count > 0,
        "expected 16 kHz mono FLAC with known length in " .. path)
    return count
end

local function normalize(values, frames)
    local bands = speech.bands
    local result = ffi.new("float[?]", #values)
    for band = 1, bands do
        local sum, squares = 0, 0
        for index = band, #values, bands do
            local value = values[index]
            sum, squares = sum + value, squares + value * value
        end
        local mean = sum / frames
        local scale = 1 / math.sqrt(math.max(squares / frames - mean ^ 2, 1e-4))
        for index = band, #values, bands do result[index - 1] = (values[index] - mean) * scale end
    end
    return result
end

local function wav_transform()
    return sm.data.log_mel(rate, frame_size, hop, speech.bands)
end

function speech.wav_input(path, device)
    local samples, sample_rate = sm.data.wav.load(path)
    assert(sample_rate == rate, "expected a 16 kHz WAV in " .. path)
    local values, frames = wav_transform()(samples)
    local normalized = normalize(values, frames)
    for i = 1, #values do values[i] = normalized[i - 1] end
    return sm.tensor(values, { 1, frames, speech.bands }, { device = device }), frames
end

local function write_features(file, records, manifest_path)
    local transform = wav_transform()
    -- LuaJIT pipe close does not report a nonzero child status. Require a success byte after the PCM.
    local process = assert(io.popen("ffmpeg -nostdin -loglevel error -xerror -f concat -safe 0"
        .. " -protocol_whitelist file,pipe -i " .. quote(manifest_path)
        .. " -map 0:a:0 -f s16le -acodec pcm_s16le - && printf '\\000'", "r"))
    local ok, problem = pcall(function()
        assert(file:write(header))
        for index, item in ipairs(records) do
            local bytes = process:read(item.samples * 2)
            assert(bytes and #bytes == item.samples * 2, "FFmpeg returned truncated audio at " .. item.id)
            local pcm = ffi.new("int16_t[?]", item.samples)
            ffi.copy(pcm, bytes, #bytes)
            local samples = {}
            for i = 1, item.samples do samples[i] = pcm[i - 1] / 32768 end
            local values, frames = transform(samples)
            local features = ffi.string(normalize(values, frames), #values * float_bytes)
            assert(file:write(("%s\t%d\t%s\n"):format(item.id, frames, item.text), features))
            if index % 256 == 0 or index == #records then
                print(("Prepared %d/%d utterances"):format(index, #records))
            end
        end
        assert(process:read(1) == "\0" and process:read(1) == nil,
            "FFmpeg failed or returned unexpected trailing audio")
    end)
    local closed = process:close()
    assert(ok, problem)
    assert(closed, "cannot close the LibriSpeech FFmpeg pipe")
end

function speech.prepare(root, output, manifest_path)
    assert(ffi.abi("le"), "LibriSpeech feature cache requires a little-endian host")
    local files = require("snowmoon.core.checkpoint_file")
    output = files.destination(output)
    manifest_path = files.destination(manifest_path)
    assert(output ~= manifest_path, "LibriSpeech cache and FFmpeg manifest must have distinct paths")
    local records = read_manifest(root)
    files.atomic_write(output, function(file)
        files.atomic_write_with_path(manifest_path, function(manifest, staged_path)
            assert(manifest:write("ffconcat version 1.0\n"))
            for _, item in ipairs(records) do
                item.samples = flac_samples(item.path)
                assert(manifest:write("file ", quote(item.path), "\n"))
            end
            assert(manifest:flush())
            write_features(file, records, staged_path)
        end)
    end)
end

local function fingerprint(file)
    assert(file:seek("set", 0))
    local identify = require("snowmoon.data.fingerprint")
    local digest = identify(function()
        local chunk, problem = file:read(65536)
        assert(problem == nil, problem)
        return chunk
    end)
    return "librispeech-cache-v1:" .. digest
end

function speech.fingerprint(path)
    assert(type(path) == "string" and path ~= "" and not path:find("\0", 1, true),
        "expected a LibriSpeech feature cache path")
    return require("snowmoon.core.checkpoint_file").with_file(path, "rb", fingerprint)
end

function speech.open(path, device)
    assert(ffi.abi("le"), "LibriSpeech feature cache requires a little-endian host")
    local file = assert(io.open(path, "rb"))
    assert(file:read(#header) == header, "invalid LibriSpeech feature cache")
    local first, size = #header, assert(file:seek("end"))
    assert(file:seek("set", first))
    local entries, speakers = {}, {}
    for line in function() return file:read("*l") end do
        local id, frames, text = line:match("^(%d+%-%d+%-%d+)\t(%d+)\t(.+)$")
        frames = tonumber(frames)
        assert(id and frames and frames > 0, "invalid LibriSpeech feature record")
        local offset, bytes = assert(file:seek()), frames * speech.bands * float_bytes
        assert(offset + bytes <= size and file:seek("cur", bytes), "truncated LibriSpeech feature record")
        entries[#entries + 1] = { id = id, text = text, frames = frames, targets = labels(text), offset = offset,
            bytes = bytes }
        speakers[id:match("^%d+")] = true
    end
    assert(#entries > 0, "empty LibriSpeech feature cache")
    table.sort(entries, function(a, b)
        if a.frames == b.frames then return a.id < b.id end
        return a.frames < b.frames
    end)

    local function batch(first_index, last)
        local width = entries[last].frames
        local values, targets, lengths, records = {}, {}, {}, {}
        for index = first_index, last do
            local slot, entry = index - first_index + 1, entries[index]
            assert(file:seek("set", entry.offset))
            local data = assert(file:read(entry.bytes))
            assert(#data == entry.bytes, "truncated LibriSpeech features")
            local count = entry.frames * speech.bands
            local features = ffi.new("float[?]", count)
            ffi.copy(features, data, #data)
            local base = (slot - 1) * width * speech.bands
            for i = 1, count do values[base + i] = features[i - 1] end
            for i = count + 1, width * speech.bands do values[base + i] = 0 end
            targets[slot], lengths[slot], records[slot] = entry.targets, entry.frames, entry
        end
        return sm.tensor(values, { #records, width, speech.bands }, { device = device }), targets, lengths, records
    end

    return {
        count = #entries,
        speakers = speakers,
        close = function() assert(file:close()) end,
        fingerprint = function() return fingerprint(file) end,
        batches = function(size, seed, skip)
            assert(type(size) == "number" and size >= 1 and size % 1 == 0, "invalid LibriSpeech batch size")
            local order = {}
            for index = 1, #entries, size do order[#order + 1] = index end
            if seed then
                local draw = random(seed)
                for index = #order, 2, -1 do
                    local other = 1 + math.floor(draw() * index)
                    order[index], order[other] = order[other], order[index]
                end
            end
            local counts = { [0] = 0 }
            for index, first in ipairs(order) do
                counts[index] = counts[index - 1] + math.min(size, #entries - first + 1)
            end
            local position = skip or 0
            return function()
                position = position + 1
                local index = order[position]
                if index then return batch(index, math.min(index + size - 1, #entries)) end
            end, counts
        end,
    }
end

return speech
