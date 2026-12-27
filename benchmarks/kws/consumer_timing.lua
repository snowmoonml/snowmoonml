-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Usage: luajit benchmarks/kws/consumer_timing.lua INSTALLED_LAUNCHER EXTRACTED_DEMO [REPETITIONS]
local now = require("benchmarks.clock")
local json = require("snowmoon.core.json")
local files = require("snowmoon.core.checkpoint_file")
assert(#arg >= 2 and #arg <= 3, "expected installed launcher, extracted demo directory, and optional repetitions")
local launcher, bundle = files.absolute(arg[1]), files.absolute(arg[2])
local count = tonumber(arg[3] or "7")
assert(count and count >= 3 and count < 2^53 and count % 1 == 0, "expected at least three repetitions")

local function quote(value)
    return "'" .. value:gsub("'", "'\\''") .. "'"
end

local first = files.with_file(bundle .. "/predictions.tsv", "rb", function(file)
    return assert(file:read("*l"), "empty prediction fixture")
end)
local name, label, confidence = first:match("^([^\t]+)\t[^\t]+\t([^\t]+)\t([^\t]+)$")
confidence = tonumber(confidence)
assert(name and not name:find("/", 1, true) and confidence and confidence >= 0 and confidence <= 1,
    "invalid prediction fixture")
local wav = "clips/" .. name
local command = "cd " .. quote(bundle) .. " && unset LUA_PATH LUA_CPATH LUA_INIT LUA_INIT_5_1 SNOWMOON_LUAJIT"
    .. " && " .. quote(launcher) .. " run examples/kws/predict.lua kws.chk " .. quote(wav)
    .. " && printf '\\001'"
local samples, update = {}, nil
for run = 1, count do
    local start = now()
    local result = files.with_open_file(assert(io.popen(command, "r")), function(pipe)
        return assert(pipe:read("*a"))
    end)
    samples[run] = now() - start
    assert(result:sub(-1) == "\1", "installed prediction process failed")
    local prediction = json.decode(result:sub(1, -2))
    local step = prediction.checkpoint_step
    assert(type(step) == "number" and step > 0 and step % 1 == 0 and (update == nil or step == update),
        "invalid or inconsistent checkpoint step")
    assert(prediction.wav == wav and prediction.label == label and type(prediction.confidence) == "number"
        and math.abs(prediction.confidence - confidence) <= 1e-4, "installed prediction changed")
    update = step
end
local first_ms = samples[1]
table.sort(samples)
local median = (samples[math.floor((count + 1) / 2)] + samples[math.ceil((count + 1) / 2)]) / 2
print(("KWS consumer_timing passed=true clip=%s label=%s step=%d processes=%d first_ms=%.3f "
    .. "min_ms=%.3f median_ms=%.3f max_ms=%.3f")
    :format(name, label, update, count, first_ms, samples[1], median, samples[count]))
