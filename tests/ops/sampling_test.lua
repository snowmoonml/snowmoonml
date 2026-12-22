-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local key = sm.random.key(1731)
local rng = sm.random.generator(1731)
local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype })
end

local function same(a, b)
    check.tensor(a:to("cpu"), b:shape(), b:to("cpu"):to_table({ flat = true }))
end

local draws = sm.randint(-3, 4, { 8192 }, key, { device = device })
assert(draws:dtype() == "int64" and draws:device() == device)
same(draws, sm.randint(-3, 4, { 8192 }, rng))
assert(rng:state_dict().block_low == 8192)
local counts = {}
for _, value in ipairs(draws:to_table({ flat = true })) do
    local index = tonumber(value)
    assert(index >= -3 and index < 4)
    counts[index] = (counts[index] or 0) + 1
end
for index = -3, 3 do assert(math.abs(counts[index] / 8192 - 1/7) < 0.02) end

local exact = sm.randint(9007199254740993LL, 9007199254740994LL, {}, key, { device = device })
assert(exact:get() == 9007199254740993LL)
local min = -9223372036854775807LL - 1LL
local wide_rng = sm.random.generator(1731)
local wide = sm.randint(min, 1LL, { 12 }, wide_rng, { device = device })
assert(wide_rng:state_dict().block_low == 12)
same(wide, sm.randint(min, 1LL, { 12 }, key))
for _, value in ipairs(wide:to_table({ flat = true })) do assert(value >= min and value < 1LL) end
wide_rng:load_state_dict(sm.random.generator(1731):state_dict())
local a = sm.randint(min, 1LL, { 4 }, wide_rng, { device = device })
local b = sm.randint(min, 1LL, { 8 }, wide_rng, { device = device })
same(sm.concat({ a, b }, 1), wide)
local narrow = sm.randint(2147483647, 2147483648, { 3 }, key, { device = device, dtype = "int32" })
assert(narrow:dtype() == "int32")
check.tensor(narrow, { 3 }, { 2147483647, 2147483647, 2147483647 })
check.fails("bounds exceed int32", function() sm.randint(-1, 2147483649, {}, key, { dtype = "int32" }) end)
check.fails("requires low < high", function() sm.randint(4, 4, {}, key) end)

local probabilities = tensor({ 0, 1, 0.25 }, { 3, 1 }):expand({ 3, 4096 })
local mask = sm.bernoulli(probabilities, key)
assert(mask:dtype() == "bool" and not mask:requires_grad())
same(mask, sm.bernoulli(probabilities:to("cpu"), key))
assert(not mask:select(1, 1):any():get())
assert(mask:select(1, 2):all():get())
local accepted = mask:select(1, 3):cast("float32"):mean():get()
assert(math.abs(accepted - 0.25) < 0.03)
-- The first word equals the integer part of the threshold in each case.
assert(not sm.bernoulli(tensor({ (1317583 + 0.5) / 2^32 }, {}), sm.random.key(767)):get())
assert(sm.bernoulli(tensor({ (3889962 + 0.5) / 2^32 }, {}), sm.random.key(1516)):get())
local invalid_p = tensor({ 0, 0 / 0, 1 })
check.fails("finite and in [0, 1]", function() sm.bernoulli(invalid_p, rng) end)
assert(rng:state_dict().block_low == 8192)
local tracked = tensor({ 0.25, 0.75 }):requires_grad_()
check.fails("captured gradient tensors", function()
    sm.remat(function(x) return x * sm.bernoulli(tracked, key):cast("float32") end)(tracked)
end)
local recompute = sm.remat(function(x, random_key) return x * sm.bernoulli(x, random_key):cast("float32") end)
recompute(tracked, key):sum():backward()
same(tracked.grad, sm.bernoulli(tracked, key):cast("float32"))

local weights = tensor({ 1, 3, 0, 6, 0, 0, 4, 0 }, { 2, 4 }, "bfloat16"):transpose(1, 2)
local classes = sm.categorical(weights, key, { axis = 1, samples = 4096, dtype = "int32" })
assert(classes:dtype() == "int32" and classes:shape()[2] == 4096)
same(classes, sm.categorical(weights:to("cpu"), key, { axis = 1, samples = 4096, dtype = "int32" }))
local rows = classes:to_table()
local histogram = { 0, 0, 0, 0 }
for _, class in ipairs(rows[1]) do histogram[class] = histogram[class] + 1 end
assert(math.abs(histogram[1] / 4096 - 0.1) < 0.025 and math.abs(histogram[2] / 4096 - 0.3) < 0.035)
assert(histogram[3] == 0 and math.abs(histogram[4] / 4096 - 0.6) < 0.035)
for _, class in ipairs(rows[2]) do assert(class == 3) end
check.tensor(sm.categorical(tensor({ 0, 7, 0 }), key), {}, { 2 })
same(sm.categorical(tensor({ 3e38, 3e38, 0 }), key, { samples = 64 }),
    sm.categorical(sm.tensor({ 3e38, 3e38, 0 }), key, { samples = 64 }))
check.fails("positive total weight", function() sm.categorical(tensor({ 0, 0 }), rng) end)
check.fails("finite, non-negative", function() sm.categorical(tensor({ 1, -0.5 }), rng) end)
assert(rng:state_dict().block_low == 8192)
local empty = sm.categorical(weights, rng, { axis = 1, samples = 0 })
assert(empty:numel() == 0 and rng:state_dict().block_low == 8192)

local saved = rng:state_dict()
local sampled = sm.categorical(weights, rng, { axis = 1, samples = 8 })
assert(rng:state_dict().block_low == 8208)
same(sampled, sm.categorical(weights:to("cpu"), sm.random.generator(0):load_state_dict(saved), { axis = 1, samples = 8 }))
print("PASS " .. device .. " seeded randint, Bernoulli, and categorical draws, parity, bounds, and generator state")
