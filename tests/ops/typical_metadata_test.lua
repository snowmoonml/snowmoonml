-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local key = sm.random.key(1234)
local probabilities = { 0.7, 0.2, 0.1 }
local logits = {}
for index = 1, 3 do logits[index] = math.log(probabilities[index]) end
local input = sm.tensor(logits, { 1, 3 }):expand({ 2048, 3 })
local draws = sm.sample_token(input, { temperature = 1, typical_p = 0.75, source = key })
local counts = { 0, 0, 0 }
for _, value in ipairs(draws:to_table()) do counts[tonumber(value)] = counts[tonumber(value)] + 1 end
assert(counts[3] == 0, "typical sampling should exclude the low-typicality token")
assert(math.abs(counts[1] / 2048 - 7 / 9) < 0.04 and math.abs(counts[2] / 2048 - 2 / 9) < 0.04)
local equal = sm.tensor({ 1, 1, 1 }, { 1, 3 }):expand({ 64, 3 })
assert(sm.sample_token(equal, { typical_p = 1, source = key }):shape()[1] == 64)
check.fails("typical_p must be", function() sm.sample_token(input, { typical_p = 0, source = key }) end)
check.fails("requires a random key or generator", function()
    sm.sample_token(input, { temperature = 1, typical_p = 0.8 })
end)

local values = sm.tensor({ 1, 2 }, { 2 })
local integers = sm.indices({ 1, 2 }, { 2 })
local bools = sm.tensor({ 1, 0 }, { 2 }, { dtype = "bool" })
assert(values:is_floating_point() and not values:is_integer() and not values:is_bool())
assert(integers:is_integer() and not integers:is_floating_point() and not integers:is_bool())
assert(bools:is_bool() and not bools:is_integer() and not bools:is_floating_point())
assert(values:is_cpu() and not values:is_cuda())
assert(values:is_contiguous())
local matrix = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 })
assert(not matrix:transpose(1, 2):is_contiguous())
assert(values:is_bool() == sm.is_bool(values))
assert(values:is_integer() == sm.is_integer(values))
assert(values:is_floating_point() == sm.is_floating_point(values))
assert(values:is_cpu() == sm.is_cpu(values))
assert(values:is_cuda() == sm.is_cuda(values))
assert(values:is_contiguous() == sm.is_contiguous(values))
print("PASS typical sampling, metadata Tensor methods, validation")
