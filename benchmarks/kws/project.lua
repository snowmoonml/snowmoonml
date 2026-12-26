-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local speech = require("examples.kws.speech_commands")
local prediction = require("examples.kws.prediction")
local model = require("examples.kws.kws_model")
local checkpoint = require("examples.training_checkpoint")
local kws_checkpoint = require("examples.kws.kws_checkpoint")
local json = require("snowmoon.core.json")

local root, project = assert(arg[1], "expected Speech Commands directory"), assert(arg[2], "expected project directory")
assert(ffi.abi("le"), "expected little-endian CUDA test logits")
local classes, batch_size = #speech.classes, 32
local network = model(speech.bands, classes, "cpu")
local steps = kws_checkpoint.load_weights(project .. "/kws.chk", network)
assert(steps == 3072, "expected the 3,072-update project checkpoint")
local paths = speech.test_paths(root)
local test = speech.open(root .. "/features-v1", "test", "cpu")
assert(test.count == 4890)
for label, count in ipairs(test.counts) do assert(#paths[label] == count, "test order and cache differ") end
local metadata_file = assert(io.open(project .. "/kws-test-logits.f32.json", "rb"),
    "missing KWS logits metadata file")
local metadata = json.decode(metadata_file:read("*a"))
metadata_file:close()
assert(type(metadata) == "table" and metadata.format == 1 and metadata.logits_format == "float32-le",
    "invalid KWS logits metadata format")
assert(metadata.split == "test", "KWS logits metadata split mismatch")
assert(metadata.class_count == classes and metadata.clip_count == test.count,
    "KWS logits metadata shape/clip count mismatch")
assert(metadata.feature_identity == test.identity, "KWS logits metadata feature identity mismatch")
assert(metadata.model_identity == kws_checkpoint.model_identity(network),
    "KWS logits metadata model identity mismatch")
local gpu = checkpoint.with_file(project .. "/kws-test-logits.f32", "rb", function(file)
    local bytes = assert(file:read("*a"))
    local count = #bytes / ffi.sizeof("float")
    assert(count == test.count * classes, "wrong CUDA snapshot size")
    local result = ffi.new("float[?]", count)
    ffi.copy(result, bytes, #bytes)
    return result
end)

local checked, correct, disagreed = 0, 0, 0
local max, squared, norm = 0, 0, 0
local locations, matches, misses = {}, {}, {}
for label = 1, classes do locations[label] = 0 end
sm.no_grad(function()
    for inputs, _, labels in test.iterate(batch_size) do
        local logits = network(inputs)
        for row, label in ipairs(labels) do
            locations[label] = locations[label] + 1
            local cpu_label, confidence = prediction.score(logits, row, classes)
            local gpu_label, best = 1, gpu[checked * classes]
            local values = {}
            for class = 1, classes do
                local expected = gpu[checked * classes + class - 1]
                local actual = logits:get(row, class)
                local delta = math.abs(actual - expected)
                assert(delta < math.huge, "non-finite logits")
                if expected > best then gpu_label, best = class, expected end
                max, squared, norm = math.max(max, delta), squared + delta ^ 2, norm + expected ^ 2
                values[class] = actual
            end
            checked = checked + 1
            if cpu_label ~= gpu_label then disagreed = disagreed + 1 end
            local item = { path = paths[label][locations[label]], actual = cpu_label, expected = label,
                confidence = confidence, values = values }
            if cpu_label == label then
                correct = correct + 1
                matches[label] = matches[label] or item
            else
                misses[label] = misses[label] or item
            end
        end
    end
end)
test.close()
local relative = math.sqrt(squared / norm)
print(("CPU vs CUDA | %d clips | top-1 %.2f%% (%d/%d) | %d disagreements | max abs %.9g | relative L2 %.9g")
    :format(checked, 100 * correct / checked, correct, checked, disagreed, max, relative))
assert(checked == test.count and disagreed == 0 and max <= 5e-4 and relative <= 1e-5, "CPU and CUDA predictions differ")

local examples = {}
for _, label in ipairs({ 1, 2, 3, 11, 12 }) do examples[#examples + 1] = assert(matches[label]) end
local errors = 0
for label = 1, classes do
    if misses[label] then
        examples[#examples + 1] = misses[label]
        errors = errors + 1
        if errors == 3 then break end
    end
end
assert(errors == 3, "expected three examples of real model errors")

checkpoint.with_file(project .. "/predictions.tsv", "wb", function(manifest)
    for _, item in ipairs(examples) do
        local stem = assert(item.path:match("([^/]+)%.wav$")):gsub("%.wav$", "")
        local name = speech.classes[item.expected] .. "-" .. stem .. ".wav"
        local values = speech.wav_features(item.path)
        local input = sm.tensor(values, { 1, speech.frames, speech.bands })
        local logits = sm.no_grad(network.forward, network, input)
        local index, confidence = prediction.score(logits, 1, classes)
        assert(index == item.actual and math.abs(confidence - item.confidence) <= 1e-5, "WAV prediction differs from cache")
        for class = 1, classes do assert(math.abs(logits:get(1, class) - item.values[class]) <= 1e-4) end
        local wav = checkpoint.with_file(item.path, "rb", function(file) return assert(file:read("*a")) end)
        checkpoint.with_file(project .. "/clips/" .. name, "wb", function(file) assert(file:write(wav)) end)
        assert(manifest:write(("%s\t%s\t%s\t%.10f\n"):format(name, speech.classes[item.expected], speech.classes[index], confidence)))
        print(("WAV | %s | expected %s | predicted %s | %.2f%% confidence")
            :format(name, speech.classes[item.expected], speech.classes[index], 100 * confidence))
    end
end)
print(("PASS official test parity and %d raw WAV replays, including %d model errors"):format(#examples, errors))
