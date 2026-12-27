-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
assert(#arg == 2, "usage: kws_demo.lua PREDICTIONS.tsv ACTUAL.jsonl")

local expected, step, count, max_delta = {}, nil, 0, 0
for line in io.lines(arg[1]) do
    local name, label, confidence = line:match("^([^\t]+)\t[^\t]+\t([^\t]+)\t([^\t]+)$")
    confidence = tonumber(confidence)
    assert(name and not expected[name] and confidence and confidence >= 0 and confidence <= 1,
        "invalid Speech Commands reference row")
    expected[name] = { label = label, confidence = confidence }
end

for line in io.lines(arg[2]) do
    local result = sm.json.decode(line)
    assert(type(result.wav) == "string", "missing WAV name")
    local name = result.wav:match("^clips/([^/]+)$")
    local row = assert(expected[name], "unknown or repeated Speech Commands WAV: " .. result.wav)
    local update = result.checkpoint_step
    assert(type(update) == "number" and update >= 1 and update < 2^53 and update % 1 == 0
        and (step == nil or update == step), "invalid or inconsistent Speech Commands checkpoint step")
    assert(type(result.confidence) == "number" and result.confidence >= 0 and result.confidence <= 1,
        "invalid Speech Commands confidence")
    local delta = math.abs(row.confidence - result.confidence)
    assert(result.label == row.label and delta <= 1e-4, "Speech Commands prediction changed: " .. name)
    expected[name], step, count, max_delta = nil, update, count + 1, math.max(delta, max_delta)
end
assert(count > 0 and next(expected) == nil, "incomplete Speech Commands prediction replay")
print(("PASS installed Speech Commands demo | clips %d | step %d | max confidence difference %.9g")
    :format(count, step, max_delta))
