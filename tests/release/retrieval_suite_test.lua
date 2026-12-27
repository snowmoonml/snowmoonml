-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local workload = require("benchmarks.stage4.retrieval_workload")
local check = require("tests.check")

local words, next_id = {}, 1
local function id(word)
    if not words[word] then words[word], next_id = next_id, next_id + 1 end
    return words[word]
end
local tokenizer = {}
function tokenizer:encode(text)
    local output = {}
    for word in text:gmatch("%S+") do
        local base, punct = word:match("^(.-)([%.,!%?])$")
        if base and base ~= "" then
            output[#output + 1] = id(base)
            output[#output + 1] = id(punct)
        else
            output[#output + 1] = id(word)
        end
    end
    return output
end
local default = workload.prepare(tokenizer)
local extended = workload.prepare(tokenizer, { suite = "extended" })
assert(default.suite == "default" and extended.suite == "extended")
assert(#default.train == 4 and #default.held_out == 2)
assert(#extended.train == 8 and #extended.held_out == 6)
assert(#default.train < #extended.train and #default.held_out < #extended.held_out)
assert(default.identity ~= extended.identity)
assert(workload.prepare(tokenizer, { suite = "default" }).identity == default.identity)
check.fails("unknown retrieval workload option", function() workload.prepare(tokenizer, { extra = true }) end)
check.fails("retrieval suite must be 'default' or 'extended'", function()
    workload.prepare(tokenizer, { suite = "other" })
end)
local ids, targets, examples = workload.training_batch(extended, "cpu", 24, 37, 1)
assert(ids:shape()[1] == 2 and ids:shape()[2] == 24 and targets:shape()[1] == 2)
local seen = {}
for index = 1, 16 do
    local _, _, selected = workload.training_batch(extended, "cpu", 24, 37, index)
    assert(not seen[selected], "training batch repeated an example inside one epoch")
    seen[selected] = true
end
assert(examples:match("%d+,%d+"))
print("PASS extended retrieval suite has diverse held-out cases, separate identity, and complete training coverage")
