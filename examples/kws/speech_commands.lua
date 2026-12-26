-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local json = require("snowmoon.core.json")
local fingerprint = require("snowmoon.data.fingerprint")
local checkpoint_file = require("snowmoon.core.checkpoint_file")
local identify_bytes = require("examples.data_fingerprint")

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

local manifest_format = "snowmoon.kws.features.v3"
local window, hop, silence_hop = 400, 160, rate / 2

local function array(values) return setmetatable(values or {}, json.array) end
local function object(values) return setmetatable(values or {}, json.object) end

local function split_entries(root, split)
    local train_root, test_root = root .. "/train", root .. "/test"
    local validation, testing = {}, {}
    for path in io.lines(train_root .. "/validation_list.txt") do validation[path:gsub("%s+$", "")] = true end
    for path in io.lines(train_root .. "/testing_list.txt") do testing[path:gsub("%s+$", "")] = true end
    local splits = { train = {}, validation = {}, test = {} }
    for _, name in pairs(splits) do
        for class = 1, #speech.classes do name[class] = {} end
    end
    for entry in io.lines(train_root .. "/.files") do
        local path = entry:match("^%./(.*)$")
        local directory = assert(path and path:match("^([%w_]+)/[%w_%-]+%.wav$"), "invalid training WAV path")
        assert(not (validation[path] and testing[path]), "overlapping Speech Commands splits")
        if directory == "_background_noise_" then
            local target = path == "_background_noise_/running_tap.wav" and "validation" or "train"
            table.insert(splits[target][silence], { path = train_root .. "/" .. path,
                relative = "train/" .. path })
        elseif not testing[path] then
            local target = validation[path] and "validation" or "train"
            table.insert(splits[target][labels[directory] or unknown], { path = train_root .. "/" .. path,
                relative = "train/" .. path })
        end
    end
    for entry in io.lines(test_root .. "/.files") do
        local directory, filename = entry:match("^%./([%w_]+)/([%w_%.%-]+%.wav)$")
        assert(directory, "invalid test WAV path")
        local class = assert(labels[directory], "unknown directory in official test set")
        if class == unknown then
            directory, filename = filename:match("^(%w+)_(.+)%.wav$")
            assert(directory, "invalid unknown-word filename")
        end
        if class ~= silence then
            assert(testing[directory .. "/" .. filename], "official test recording missing from holdout: " .. entry)
        end
        table.insert(splits.test[class], { path = test_root .. "/" .. entry,
            relative = "test/" .. entry:gsub("^%./", "") })
    end
    return splits[split]
end

function speech.test_paths(root)
    local entries = split_entries(root, "test")
    local paths = {}
    for class = 1, #entries do
        paths[class] = {}
        for index, entry in ipairs(entries[class]) do paths[class][index] = entry.path end
    end
    return paths
end

local function feature_path(root, split, class, suffix)
    return ("%s/%s.%s.%s"):format(root, split, speech.classes[class], suffix)
end

local function manifest_path(root, split)
    return ("%s/%s.manifest.json"):format(root, split)
end

local function canonical_hash(value, source_only)
    local a, b, length = 0, 0, 0
    local function feed(text)
        text = tostring(text)
        length = length + #text
        for index = 1, #text do
            local byte = text:byte(index)
            a = (a * 257 + byte) % 2147483647
            b = (b * 65599 + byte) % 2147483629
        end
    end
    local function visit(item, depth, root)
        assert(depth <= 64, "Speech Commands manifest is nested too deeply")
        local kind = type(item)
        if kind == "string" then
            feed("s:")
            feed(#item .. ":" .. item .. ";")
        elseif kind == "number" then
            assert(item == item and math.abs(item) < math.huge, "manifest contains a non-finite number")
            feed("n:")
            feed(string.format("%.17g", item) .. ";")
        elseif kind == "boolean" then
            feed(item and "t" or "f")
        elseif kind == "table" then
            local keys = {}
            for key in pairs(item) do
                if not (root and (key == "identity" or (source_only and key == "artifacts"))) then
                    keys[#keys + 1] = key
                end
            end
            table.sort(keys, function(left, right)
                local lt, rt = type(left), type(right)
                if lt ~= rt then return lt < rt end
                if lt == "number" then return left < right end
                return tostring(left) < tostring(right)
            end)
            feed("t{" .. #keys .. ":")
            for _, key in ipairs(keys) do
                visit(key, depth + 1, false)
                visit(item[key], depth + 1, false)
            end
            feed("}")
        else
            error("manifest contains unsupported value type: " .. kind)
        end
    end
    visit(value, 0, true)
    return ("%d-%d-%d"):format(length, a, b)
end

local function contents_fingerprint(file)
    assert(file:seek("set", 0))
    return fingerprint(function()
        local chunk, problem = file:read(65536)
        assert(problem == nil, problem)
        return chunk
    end)
end

local function expected_recipe()
    return object({
        rate = rate,
        frames = speech.frames,
        bands = speech.bands,
        header = header,
        feature_count = feature_count,
        normalization = "logmel_plus_10_div5",
        window = window,
        hop = hop,
        silence_hop = silence_hop,
    })
end

local function build_manifest(root, split, entries)
    entries = entries or split_entries(root, split)
    local groups = {}
    for class = 1, #speech.classes do
        assert(#entries[class] > 0, "empty Speech Commands class " .. speech.classes[class])
        local files = {}
        for index, entry in ipairs(entries[class]) do
            files[index] = object({ path = entry.relative,
                fingerprint = checkpoint_file.with_file(entry.path, "rb", contents_fingerprint) })
        end
        groups[class] = object({ class = speech.classes[class], files = array(files) })
    end
    local classes = {}
    for class = 1, #speech.classes do classes[class] = speech.classes[class] end
    return object({
        format = manifest_format,
        split = split,
        recipe = expected_recipe(),
        classes = array(classes),
        groups = array(groups),
    })
end

local function valid_manifest(manifest, split)
    if type(manifest) ~= "table" or manifest.format ~= manifest_format or manifest.split ~= split then
        return false
    end
    local recipe, expected = manifest.recipe, expected_recipe()
    if type(recipe) ~= "table" then return false end
    for key, value in pairs(expected) do
        if recipe[key] ~= value then return false end
    end
    if type(manifest.classes) ~= "table" or #manifest.classes ~= #speech.classes then return false end
    for class = 1, #speech.classes do
        if manifest.classes[class] ~= speech.classes[class] then return false end
    end
    if type(manifest.groups) ~= "table" or #manifest.groups ~= #speech.classes then return false end
    if type(manifest.artifacts) ~= "table" or #manifest.artifacts ~= #speech.classes then return false end
    for class = 1, #speech.classes do
        local group = manifest.groups[class]
        if type(group) ~= "table" or group.class ~= speech.classes[class]
            or type(group.files) ~= "table" or #group.files == 0 then
            return false
        end
        for _, entry in ipairs(group.files) do
            if type(entry) ~= "table" or type(entry.path) ~= "string"
                or type(entry.fingerprint) ~= "string" then
                return false
            end
        end
        local artifact = manifest.artifacts[class]
        if type(artifact) ~= "table" or type(artifact.fingerprint) ~= "string"
            or not artifact.fingerprint:match("^%d+%-%d+%-%d+$")
            or type(artifact.count) ~= "number" or artifact.count <= 0 or artifact.count >= 2^53
            or artifact.count % 1 ~= 0 then
            return false
        end
        if (class ~= silence or split == "test") and artifact.count ~= #group.files then return false end
    end
    if type(manifest.identity) ~= "string" or manifest.identity ~= canonical_hash(manifest) then
        return false
    end
    return true
end

local function load_manifest(root, split)
    local file = io.open(manifest_path(root, split), "rb")
    if file == nil then return nil end
    local content = file:read("*a")
    file:close()
    local ok, decoded = pcall(function()
        local value = json.decode(content)
        if valid_manifest(value, split) then return value end
    end)
    if ok then return decoded end
end

function speech.manifest(root, split)
    if split ~= "train" and split ~= "validation" and split ~= "test" then
        error("invalid Speech Commands split", 2)
    end
    return assert(load_manifest(root, split), "missing or invalid Speech Commands feature manifest for split " .. split)
end

function speech.verify(root, source_root, split)
    local manifest = speech.manifest(root, split)
    local expected = build_manifest(source_root, split)
    assert(canonical_hash(manifest, true) == canonical_hash(expected, true),
        "Speech Commands source content, order, split, labels, or recipe changed since cache preparation")
    local dataset = speech.open(root, split, "cpu")
    dataset.close()
    assert(dataset.identity == manifest.identity, "Speech Commands feature cache changed during verification")
    return dataset.identity
end

local function feature_extractor()
    local transform = sm.data.log_mel(rate, window, hop, speech.bands)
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

local function verified_files(root, split, manifest)
    local files, counts = {}, {}
    local ok, problem = pcall(function()
        for class, artifact in ipairs(manifest.artifacts) do
            local path = feature_path(root, split, class, artifact.fingerprint .. ".f32")
            local file = assert(io.open(path, "rb"))
            files[class] = file
            assert(cached_count(file) == artifact.count, "invalid feature cache: " .. path)
            assert(contents_fingerprint(file) == artifact.fingerprint,
                "Speech Commands feature cache content differs from manifest: " .. path)
            counts[class] = artifact.count
        end
    end)
    if not ok then
        for _, file in ipairs(files) do file:close() end
        error(problem, 0)
    end
    return files, counts
end

function speech.prepare(root, output, split)
    assert(ffi.abi("le"), "Speech Commands feature cache requires a little-endian host")
    assert(split == "train" or split == "validation" or split == "test", "invalid Speech Commands split")
    local entries = split_entries(root, split)
    local manifest = build_manifest(root, split, entries)
    local existing = load_manifest(output, split)
    if existing and canonical_hash(existing, true) == canonical_hash(manifest, true) then
        local valid, files, counts = pcall(verified_files, output, split, existing)
        if valid then
            for class, file in ipairs(files) do
                file:close()
                print(("%s | %-10s | %d clips"):format(split, speech.classes[class], counts[class]))
            end
            return existing, false
        end
    end

    local extract = feature_extractor()
    local buffer = record(feature_count)
    local pid = ffi.C.getpid()
    local temporary_files, artifacts = {}, {}
    local ok, problem = pcall(function()
        for class = 1, #speech.classes do
            local temporary = feature_path(output, split, class, ("%d.partial"):format(pid))
            temporary_files[#temporary_files + 1] = temporary
            local count = checkpoint_file.with_file(temporary, "wb", function(file)
                assert(file:write(header))
                local written = 0
                local function write(samples)
                    local values = extract(samples)
                    for i = 1, feature_count do buffer[i - 1] = values[i] end
                    assert(file:write(ffi.string(buffer, record_bytes)))
                    written = written + 1
                end
                for index, entry in ipairs(entries[class]) do
                    local bytes = checkpoint_file.with_file(entry.path, "rb",
                        function(input) return assert(input:read("*a")) end)
                    assert(identify_bytes(bytes) == manifest.groups[class].files[index].fingerprint,
                        "Speech Commands WAV changed during cache preparation: " .. entry.path)
                    local samples, sample_rate = sm.data.wav.decode(bytes)
                    assert(sample_rate == rate, "unexpected sample rate in " .. entry.path)
                    if class == silence and split ~= "test" then
                        for start = 1, #samples - rate + 1, silence_hop do
                            local clip = {}
                            for i = 1, rate do clip[i] = samples[start + i - 1] end
                            write(clip)
                        end
                    else
                        write(samples)
                    end
                end
                assert(written > 0)
                return written
            end)
            artifacts[class] = object({ count = count,
                fingerprint = checkpoint_file.with_file(temporary, "rb", contents_fingerprint) })
        end
        -- Existing manifests refer to their own feature files until the new manifest is published.
        for class, artifact in ipairs(artifacts) do
            assert(os.rename(temporary_files[class],
                feature_path(output, split, class, artifact.fingerprint .. ".f32")))
        end
        manifest.artifacts = array(artifacts)
        manifest.identity = canonical_hash(manifest)
        checkpoint_file.atomic_write(manifest_path(output, split), function(file)
            assert(file:write(json.encode(manifest), "\n"))
        end)
    end)
    if not ok then
        for _, path in ipairs(temporary_files) do os.remove(path) end
        error(problem, 0)
    end
    for class = 1, #speech.classes do
        print(("%s | %-10s | %d clips"):format(split, speech.classes[class], artifacts[class].count))
    end
    return manifest, true
end

function speech.open(root, split, device)
    assert(ffi.abi("le"), "Speech Commands feature cache requires a little-endian host")
    local manifest = load_manifest(root, split)
    assert(manifest ~= nil, "missing or invalid Speech Commands feature manifest for split " .. tostring(split))
    local files, counts = verified_files(root, split, manifest)
    local total = 0
    for _, count in ipairs(counts) do total = total + count end
    local data = { count = total, counts = counts, identity = manifest.identity, manifest = manifest }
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

    function data.sample(size, seed, initial_state)
        local modulus = 2147483647
        local state = initial_state or seed
        assert(type(state) == "number" and state >= 1 and state < modulus and state % 1 == 0,
            "Speech Commands sampler seed/state must be an integer between 1 and 2147483646")
        local function draw()
            state = (state * 48271) % modulus
            return state / modulus
        end
        local function next_batch()
            return batch(size, function()
                local class = 1 + math.floor(draw() * #files)
                return class, 1 + math.floor(draw() * counts[class])
            end)
        end
        local function get_state() return state end
        local function set_state(value)
            assert(type(value) == "number" and value >= 1 and value < modulus and value % 1 == 0,
                "Speech Commands sampler state must be an integer between 1 and 2147483646")
            state = value
        end
        return next_batch, get_state, set_state
    end

    function data.sampler_state(seed, batch_size, steps)
        local modulus = 2147483647
        assert(type(seed) == "number" and seed >= 1 and seed < modulus and seed % 1 == 0,
            "Speech Commands sampler seed must be an integer between 1 and 2147483646")
        assert(type(batch_size) == "number" and batch_size >= 1 and batch_size % 1 == 0,
            "Speech Commands sampler batch size must be a positive integer")
        assert(type(steps) == "number" and steps >= 0 and steps % 1 == 0,
            "Speech Commands sampler steps must be a non-negative integer")
        local state = seed
        for _ = 1, 2 * batch_size * steps do state = (state * 48271) % modulus end
        return state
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
