-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local key = sm.random.key(99)
local probabilities = { 0.6, 0.3, 0.1 }
local logits = {}
for index = 1, 3 do logits[index] = math.log(probabilities[index]) end
local input = sm.tensor(logits, { 1, 3 }):expand({ 2048, 3 })
local draws = sm.sample_token(input, { temperature = 1, min_p = 0.3, source = key })
local counts = { 0, 0, 0 }
for _, value in ipairs(draws:to_table()) do counts[tonumber(value)] = counts[tonumber(value)] + 1 end
assert(counts[3] == 0, "min_p should exclude tokens below the relative threshold")
assert(math.abs(counts[1] / 2048 - 2 / 3) < 0.04 and math.abs(counts[2] / 2048 - 1 / 3) < 0.04)
check.fails("min_p must be in [0, 1)", function() sm.sample_token(input, { min_p = 1, source = key }) end)
check.fails("requires a random key or generator", function()
    sm.sample_token(input, { temperature = 1, min_p = 0.5 })
end)

local prompt = sm.indices({ 1, 2 }, { 1, 2 }, { dtype = "int64" })
local model = function(ids)
    local batch = ids:shape()[1]
    local values = {}
    for row = 1, batch do
        values[#values + 1] = 2
        values[#values + 1] = 1
        values[#values + 1] = 0
    end
    return sm.tensor(values, { batch, 3 })
end
local generated = sm.generation.generate(model, prompt, {
    max_new_tokens = 2, do_sample = true, temperature = 1, min_p = 0.5, source = key,
})
assert(generated.sequences:shape()[1] == 1 and generated.sequences:shape()[2] == 4)
check.fails("generation min_p must be in [0, 1)", function()
    sm.generation.generate(model, prompt, { max_new_tokens = 1, min_p = 1, source = key })
end)
local beam_model = function(ids)
    local batch = ids:shape()[1]
    local values = {}
    for row = 1, batch do
        values[#values + 1] = 2
        values[#values + 1] = 1
        values[#values + 1] = 0
        values[#values + 1] = -1
    end
    return sm.tensor(values, { batch, 4 })
end
local beam_generated = sm.generation.generate(beam_model, prompt, {
    max_new_tokens = 2, do_sample = true, num_beams = 2, temperature = 1,
    typical_p = 0.8, source = key,
})
assert(beam_generated.sequences:shape()[1] == 1 and beam_generated.sequences:shape()[2] == 4)
print("PASS min_p sampling, generation option validation, and typical_p beam sampling")
