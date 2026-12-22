-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local random = require("snowmoon.core.random")

ffi.cdef[[int getpid(void);]]

local speech = {
    classes = { "down", "go", "left", "no", "off", "on", "right", "stop", "up", "yes", "_silence_", "_unknown_" },
    frames = 98,
    bands = 24,
}
local silence, unknown = 11, 12
local labels = {}
for index, class in ipairs(speech.classes) do labels[class] = index end
local rate = 16000
local feature_count = speech.frames * speech.bands
local record = ffi.typeof("float[?]")
local record_bytes = ffi.sizeof("float") * feature_count
local header = "SNOWMOON KWS LOGMEL F32LE V1\n"

local function split_paths(root)
    local train_root, test_root = root .. "/train", root .. "/test"
    local validation, testing = {}, {}
    for path in io.lines(train_root .. "/validation_list.txt") do validation[path:gsub("%s+$", "")] = true end
    for path in io.lines(train_root .. "/testing_list.txt") do testing[path:gsub("%s+$", "")] = true end
    local splits = { train = {}, validation = {}, test = {} }
    for _, split in pairs(splits) do
        for class = 1, #speech.classes do split[class] = {} end
    end
    for entry in io.lines(train_root .. "/.files") do
        local path = entry:match("^%./(.*)$")
        local directory = assert(path and path:match("^([%w_]+)/[%w_%-]+%.wav$"), "invalid training WAV path")
        assert(not (validation[path] and testing[path]), "overlapping Speech Commands splits")
        if directory == "_background_noise_" then
            local split = path == "_background_noise_/running_tap.wav" and "validation" or "train"
            table.insert(splits[split][silence], train_root .. "/" .. path)
        elseif not testing[path] then
            local split = validation[path] and "validation" or "train"
            table.insert(splits[split][labels[directory] or unknown], train_root .. "/" .. path)
        end
    end
    for entry in io.lines(test_root .. "/.files") do
        local directory, filename = entry:match("^%./([%w_]+)/([%w_.%-]+%.wav)$")
        assert(directory, "invalid test WAV path")
        local class = assert(labels[directory], "unknown directory in official test set")
        if class == unknown then
            directory, filename = filename:match("^(%w+)_(.+)%.wav$")
            assert(directory, "invalid unknown-word filename")
        end
        if class ~= silence then
            assert(testing[directory .. "/" .. filename], "official test recording missing from holdout: " .. entry)
        end
        table.insert(splits.test[class], test_root .. "/" .. entry)
    end
    return splits
end

local function feature_path(root, split, class)
    return ("%s/%s.%s.f32"):format(root, split, speech.classes[class])
end

function speech.test_paths(root)
    return split_paths(root).test
end

local function feature_extractor()
    local transform = sm.data.log_mel(rate, 400, 160, speech.bands)
    return function(samples)
        for i = #samples, rate + 1, -1 do samples[i] = nil end
        local values, frames = transform(samples, rate)
        assert(frames == speech.frames)
        for i, value in ipairs(values) do values[i] = (value + 10) / 5 end
        return values
    end
end

function speech.wav_features(path)
    local samples, sample_rate = sm.data.wav.load(path)
    assert(sample_rate == rate, "unexpected sample rate in " .. path)
    return feature_extractor()(samples)
end

local function cached_count(file)
    if file:read(#header) ~= header then return nil end
    local size = file:seek("end")
    if size and size > #header and (size - #header) % record_bytes == 0 then
        return (size - #header) / record_bytes
    end
end

function speech.prepare(root, output, split)
    assert(ffi.abi("le"), "Speech Commands feature cache requires a little-endian host")
    assert(split == "train" or split == "validation" or split == "test", "invalid Speech Commands split")
    local paths = split_paths(root)[split]
    local extract = feature_extractor()
    local buffer = record(feature_count)

    for class, files in ipairs(paths) do
        assert(#files > 0, "empty Speech Commands class " .. speech.classes[class])
        local path = feature_path(output, split, class)
        local previous = io.open(path, "rb")
        local count = previous and cached_count(previous)
        if previous then previous:close() end
        if not count or (not (class == silence and split ~= "test") and count ~= #files) then
            local temporary = ("%s.%d.partial"):format(path, ffi.C.getpid())
            local file = assert(io.open(temporary, "wb"))
            assert(file:write(header))
            count = 0
            local function write(samples)
                local values = extract(samples)
                for i = 1, feature_count do
                    buffer[i - 1] = values[i]
                end
                assert(file:write(ffi.string(buffer, record_bytes)))
                count = count + 1
            end
            for _, wav_path in ipairs(files) do
                local samples, sample_rate = sm.data.wav.load(wav_path)
                assert(sample_rate == rate, "unexpected sample rate in " .. wav_path)
                if class == silence and split ~= "test" then
                    for start = 1, #samples - rate + 1, rate / 2 do
                        local clip = {}
                        for i = 1, rate do clip[i] = samples[start + i - 1] end
                        write(clip)
                    end
                else
                    write(samples)
                end
            end
            assert(file:close() and count > 0)
            assert(os.rename(temporary, path))
        end
        print(("%s | %-10s | %d clips"):format(split, speech.classes[class], count))
    end
end

function speech.open(root, split, device)
    assert(ffi.abi("le"), "Speech Commands feature cache requires a little-endian host")
    local files, counts, total = {}, {}, 0
    for class = 1, #speech.classes do
        local path = feature_path(root, split, class)
        files[class] = assert(io.open(path, "rb"))
        counts[class] = assert(cached_count(files[class]), "invalid feature cache: " .. path)
        total = total + counts[class]
    end
    local data = { count = total, counts = counts }
    local buffer = record(feature_count)
    local options = { device = device }

    local function batch(size, next_clip)
        local values, targets = {}, {}
        for i = 1, size do
            local class, index = next_clip()
            if not class then break end
            local file = files[class]
            assert(file:seek("set", #header + (index - 1) * record_bytes))
            local bytes = assert(file:read(record_bytes))
            assert(#bytes == record_bytes, "truncated Speech Commands feature cache")
            ffi.copy(buffer, bytes, record_bytes)
            local base = (i - 1) * feature_count
            for column = 1, feature_count do values[base + column] = buffer[column - 1] end
            targets[i] = class
        end
        if #targets == 0 then return end
        return sm.tensor(values, { #targets, speech.frames, speech.bands }, options), sm.indices(targets, nil, options),
            targets
    end

    function data.sample(size, seed)
        local draw = random(seed)
        return function()
            return batch(size, function()
                local class = 1 + math.floor(draw() * #files)
                return class, 1 + math.floor(draw() * counts[class])
            end)
        end
    end

    function data.iterate(size)
        local class, index = 1, 1
        return function()
            return batch(size, function()
                if class > #files then return end
                local current_class, current_index = class, index
                index = index + 1
                if index > counts[class] then class, index = class + 1, 1 end
                return current_class, current_index
            end)
        end
    end

    function data.close()
        for _, file in ipairs(files) do file:close() end
    end
    return data
end

return speech
