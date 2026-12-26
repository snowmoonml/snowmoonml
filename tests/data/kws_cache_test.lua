-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local speech = require("examples.kws.speech_commands")

local source = os.tmpname()
local features = os.tmpname()
os.remove(source)
os.remove(features)
assert(os.execute("mkdir -p '" .. source .. "/train' '" .. source .. "/test' '" .. features .. "'"))
local function write(path, content)
    local file = assert(io.open(path, "wb"))
    assert(file:write(content))
    assert(file:close())
end

local function wav_samples(amplitude)
    local samples = {}
    for index = 1, 16000 do
        samples[index] = amplitude * math.sin(index * 0.05)
    end
    return samples
end
local function save_wav(path, amplitude)
    assert(os.execute("mkdir -p '" .. path:match("^(.*)/[^/]+$") .. "'"))
    sm.data.wav.save(path, wav_samples(amplitude), 16000, { bits = 16, overwrite = true })
end

local files, validation, testing, test_files = {}, {}, {}, {}
for class_index, class in ipairs(speech.classes) do
    if class == "_silence_" then
        save_wav(source .. "/train/_background_noise_/noise.wav", 0.1)
        save_wav(source .. "/train/_background_noise_/running_tap.wav", 0.05)
        save_wav(source .. "/test/_silence_/test.wav", 0.02)
        files[#files + 1] = "./_background_noise_/noise.wav"
        files[#files + 1] = "./_background_noise_/running_tap.wav"
        validation[#validation + 1] = "_background_noise_/running_tap.wav"
        test_files[#test_files + 1] = "./_silence_/test.wav"
    elseif class == "_unknown_" then
        save_wav(source .. "/train/_unknown_/train.wav", 0.1 + class_index * 0.01)
        save_wav(source .. "/train/_unknown_/val.wav", 0.2 + class_index * 0.01)
        save_wav(source .. "/test/_unknown_/foo_bar.wav", 0.03)
        files[#files + 1] = "./_unknown_/train.wav"
        files[#files + 1] = "./_unknown_/val.wav"
        validation[#validation + 1] = "_unknown_/val.wav"
        testing[#testing + 1] = "foo/bar"
        test_files[#test_files + 1] = "./_unknown_/foo_bar.wav"
    else
        save_wav(source .. "/train/" .. class .. "/train.wav", 0.1 + class_index * 0.01)
        save_wav(source .. "/train/" .. class .. "/val.wav", 0.2 + class_index * 0.01)
        save_wav(source .. "/test/" .. class .. "/test.wav", 0.03 + class_index * 0.005)
        files[#files + 1] = "./" .. class .. "/train.wav"
        files[#files + 1] = "./" .. class .. "/val.wav"
        if class == "down" then
            save_wav(source .. "/train/down/extra.wav", 0.31)
            files[#files + 1] = "./down/extra.wav"
        end
        validation[#validation + 1] = class .. "/val.wav"
        testing[#testing + 1] = class .. "/test.wav"
        test_files[#test_files + 1] = "./" .. class .. "/test.wav"
    end
end
table.sort(files)
write(source .. "/train/.files", table.concat(files, "\n") .. "\n")
write(source .. "/train/validation_list.txt", table.concat(validation, "\n") .. "\n")
write(source .. "/train/testing_list.txt", table.concat(testing, "\n") .. "\n")
table.sort(test_files)
write(source .. "/test/.files", table.concat(test_files, "\n") .. "\n")

local manifest, rebuilt = speech.prepare(source, features, "train")
assert(rebuilt == true and type(manifest.identity) == "string" and manifest.split == "train")
local reused, second_rebuilt = speech.prepare(source, features, "train")
assert(second_rebuilt == false and reused.identity == manifest.identity)
speech.prepare(source, features, "validation")
speech.prepare(source, features, "test")
local opened = speech.open(features, "train", "cpu")
assert(opened.identity == manifest.identity and opened.count > 0)
assert(speech.verify(features, source, "train") == manifest.identity)
opened.close()

-- A same-size content replacement must invalidate and rebuild the complete split.
local replaced = source .. "/train/down/train.wav"
save_wav(replaced, 0.65)
check.fails("changed since cache preparation", function() speech.verify(features, source, "train") end)
local rename = os.rename
os.rename = function(from, to)
    if to == features .. "/train.manifest.json" then return nil, "manifest publication failed" end
    return rename(from, to)
end
local published, problem = pcall(speech.prepare, source, features, "train")
os.rename = rename
assert(not published and tostring(problem):find("manifest publication failed", 1, true))
local prior = speech.open(features, "train", "cpu")
assert(prior.identity == manifest.identity)
prior.close()
local replaced_manifest, replaced_rebuilt = speech.prepare(source, features, "train")
assert(replaced_rebuilt == true and replaced_manifest.identity ~= manifest.identity)
local opened_replaced = speech.open(features, "train", "cpu")
assert(opened_replaced.identity == replaced_manifest.identity)
opened_replaced.close()

-- Reordering identical source files is a different ordered source identity.
local lines = {}
local file = assert(io.open(source .. "/train/.files", "rb"))
for line in file:lines() do lines[#lines + 1] = line end
file:close()
local first, second
for index, line in ipairs(lines) do
    if line == "./down/train.wav" then first = index end
    if line == "./down/extra.wav" then second = index end
end
assert(first and second)
lines[first], lines[second] = lines[second], lines[first]
write(source .. "/train/.files", table.concat(lines, "\n") .. "\n")
local reordered_manifest, reordered_rebuilt = speech.prepare(source, features, "train")
assert(reordered_rebuilt == true and reordered_manifest.identity ~= replaced_manifest.identity)

-- Missing manifests and damaged feature files are rejected instead of reused.
assert(os.remove(features .. "/train.manifest.json"))
check.fails("missing or invalid Speech Commands feature manifest", function()
    speech.open(features, "train", "cpu")
end)
local rebuilt_manifest, rebuilt_missing = speech.prepare(source, features, "train")
assert(rebuilt_missing == true and rebuilt_manifest.identity == reordered_manifest.identity)
local valid = speech.manifest(features, "validation")
local path = features .. "/validation.down." .. valid.artifacts[1].fingerprint .. ".f32"
local cache_file = assert(io.open(path, "r+b"))
local header_size = #"SNOWMOON KWS LOGMEL F32LE V1\n"
assert(cache_file:seek("set", header_size))
local byte = assert(cache_file:read(1)):byte()
assert(cache_file:seek("set", header_size))
assert(cache_file:write(string.char((byte + 1) % 256)))
assert(cache_file:close())
check.fails("feature cache content differs from manifest", function()
    speech.open(features, "validation", "cpu")
end)
check.fails("feature cache content differs from manifest", function()
    speech.verify(features, source, "validation")
end)
local repaired, rebuilt_invalid = speech.prepare(source, features, "validation")
assert(rebuilt_invalid and repaired.identity == valid.identity)
cache_file = assert(io.open(path, "ab"))
cache_file:write("x")
cache_file:close()
check.fails("invalid feature cache", function()
    speech.open(features, "validation", "cpu")
end)

assert(os.execute("rm -rf '" .. source .. "' '" .. features .. "'"))
print("PASS Speech Commands feature cache manifest identity, stale/missing rebuild, reorder detection, and open validation")
