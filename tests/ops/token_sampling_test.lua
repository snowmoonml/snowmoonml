-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local device = arg[1] or "cpu"
local key = sm.random.key(811)
local sample = sm.sample_token

local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype })
end

local function same(left, right)
    assert(left:dtype() == right:dtype())
    check.tensor(left:to("cpu"), right:shape(), right:to_table({ flat = true }))
end

local function distribution(logits, temperature, top_k, top_p)
    local order, weights = {}, {}
    for index = 1, #logits do order[index] = index end
    table.sort(order, function(a, b) return logits[a] > logits[b] or (logits[a] == logits[b] and a < b) end)
    local limit = top_k > 0 and math.min(top_k, #order) or #order
    local total, prefix = 0, 0
    for rank = 1, limit do
        local weight = math.exp((logits[order[rank]] - logits[order[1]]) / temperature)
        weights[rank], total = weight, total + weight
    end
    local result = {}
    for index = 1, #logits do result[index] = 0 end
    for rank = 1, limit do
        local weight = weights[rank]
        result[order[rank]], prefix = weight, prefix + weight
        if prefix >= total * top_p then break end
    end
    for index = 1, #logits do result[index] = result[index] / prefix end
    return result
end

local function frequencies(logits, temperature, top_k, top_p)
    local input = tensor(logits)
    -- The reference starts from the rounded tensor values used by the sampler.
    local expected = distribution(input:to_table(), temperature, top_k, top_p)
    local rows = 4096
    local batched = input:reshape({ 1, #logits }):expand({ rows, #logits })
    local draws = sample(batched, { temperature = temperature, top_k = top_k, top_p = top_p, source = key, dtype = "int32" })
    assert(draws:shape()[1] == rows and draws:dtype() == "int32" and draws:device() == device)
    local counts = {}
    for _, index in ipairs(draws:to_table()) do counts[index] = (counts[index] or 0) + 1 end
    for index, probability in ipairs(expected) do
        local count = counts[index] or 0
        if probability == 0 then assert(count == 0, "a filtered token was sampled") end
        assert(math.abs(count / rows - probability) < 0.03, "token frequency differs from independent Lua reference")
    end
end

local rng = sm.random.generator(811)
local logits = tensor({ 2, 4, 4, -math.huge }):requires_grad_()
local greedy = sample(logits)
check.tensor(greedy, {}, { 2 })
assert(greedy:dtype() == "int64" and not greedy:requires_grad())
check.tensor(sample(logits, { temperature = 0, source = rng, top_p = 0.1 }), {}, { 2 })
check.tensor(sample(logits, { top_k = 1, dtype = "int32" }), {}, { 2 })
assert(rng:state_dict().block_low == 0)

local tied = tensor({ 0, 0, 0, 0 }, { 1, 4 }):expand({ 64, 4 })
local equal_two = tensor({ 1, 1 }, { 1, 2 }):expand({ 64, 2 })
same(sample(tied, { top_p = 0.5, source = key }), sm.categorical(equal_two, key))
same(sample(tied, { top_k = 2, source = key }), sm.categorical(equal_two, key))
same(sample(tied, { top_k = 10, source = key }), sample(tied, { source = key }))
same(sample(tied, { source = key }), sample(tied, { source = rng }))
assert(rng:state_dict().block_low == 64)

local weights = { math.log(6), math.log(3), 0, -math.huge }
frequencies(weights, 1, 2, 0.65) -- The top-k cutoff changes the mass used by the nucleus.
frequencies(weights, 1, 0, 0.65)
frequencies(weights, 2, 2, 0.65) -- Temperature changes which tokens enter the nucleus.
frequencies(weights, 0.5, 0, 1)
frequencies({ -3e38, 3e38 }, 3e38, 0, 1) -- Scaling first avoids overflow in the logit difference.
check.tensor(sample(tensor({ -3e38, 3e38 }), { temperature = 1e-30, source = key }), {}, { 2 })

local dense = tensor({ 1, 2, 3, 2, 1, 0, 1, 1, 0, 6, 3, 4 }, { 2, 2, 3 }, "bfloat16")
local strided = dense:transpose(2, 3)
local state = rng:state_dict()
local a = sample(strided, { axis = 2, top_k = 2, top_p = 0.9, source = rng, dtype = "int32" })
assert(rng:state_dict().block_low == 68)
local restored = sm.random.generator(0):load_state_dict(state)
local b = sample(dense:to("cpu"), { top_k = 2, top_p = 0.9, source = restored, dtype = "int32" })
same(a, b)
local empty = sample(sm.zeros({ 0, 3 }, { device = device }), { source = rng })
assert(empty:shape()[1] == 0 and rng:state_dict().block_low == 68)

-- min_tokens_to_keep keeps at least the requested prefix under top-p/top-k/min-p.
do
    local tied = tensor({ 5, 5, 1, 1 }, { 1, 4 }):expand({ 512, 4 })
    local draws = sample(tied, { top_p = 0.01, min_tokens_to_keep = 2, source = key, dtype = "int32" })
    local counts = { 0, 0, 0, 0 }
    for _, value in ipairs(draws:to_table({ flat = true })) do
        local id = tonumber(value)
        counts[id] = counts[id] + 1
    end
    assert(counts[1] > 0 and counts[2] > 0 and counts[3] == 0 and counts[4] == 0)
    local topk = tensor({ 5, 5, 1, 1 }, { 1, 4 }):expand({ 512, 4 })
    local topk_draws = sample(topk, { top_k = 1, min_tokens_to_keep = 2, source = key, dtype = "int32" })
    local top_counts = { 0, 0, 0, 0 }
    for _, value in ipairs(topk_draws:to_table({ flat = true })) do
        local id = tonumber(value)
        top_counts[id] = top_counts[id] + 1
    end
    assert(top_counts[1] > 0 and top_counts[2] > 0 and top_counts[3] == 0 and top_counts[4] == 0)
end
check.fails("min_tokens_to_keep must be", function()
    sample(logits, { source = rng, min_tokens_to_keep = 0 })
end)
check.fails("requires a random key or generator", function() sample(logits, { temperature = 0.8 }) end)
check.fails("top_p must be", function() sample(logits, { top_p = 0, source = rng }) end)
check.fails("top_k must be", function() sample(logits, { top_k = -1, source = rng }) end)
check.fails("temperature must be", function() sample(logits, { temperature = 1e100, source = rng }) end)
check.fails("temperature must be", function() sample(logits, { temperature = 1e-100, source = rng }) end)
check.fails("nonempty vocabulary", function() sample(sm.zeros({ 2, 0 }, { device = device })) end)
check.fails("finite maximum", function() sample(tensor({ -math.huge, -math.huge })) end)
check.fails("finite maximum", function() sample(tensor({ 2, math.huge }), { source = rng }) end)
check.fails("finite maximum", function() sample(tensor({ 2, 0 / 0 }), { top_k = 1, source = rng }) end)
assert(rng:state_dict().block_low == 68, "invalid distributions advanced the generator")
print("PASS " .. device .. " greedy, temperature, top-k, top-p, FP64 frequency reference, and generator replay")
