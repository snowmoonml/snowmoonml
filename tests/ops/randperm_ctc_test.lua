-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local key = sm.random.key(42)
local permutation = sm.randperm(5, key)
assert(permutation:shape()[1] == 5 and permutation:dtype() == "int64")
local seen = {}
for _, value in ipairs(permutation:to_table()) do
    value = tonumber(value)
    assert(value >= 1 and value <= 5 and not seen[value])
    seen[value] = true
end
local same = sm.randperm(5, key)
check.tensor(permutation:cast("float32"), { 5 }, { same:get(1), same:get(2), same:get(3), same:get(4), same:get(5) }, 0)
local narrowed = sm.randperm(3, key, { dtype = "int32" })
assert(narrowed:dtype() == "int32" and narrowed:shape()[1] == 3)
local empty = sm.randperm(0, key)
assert(empty:shape()[1] == 0 and empty:dtype() == "int64")
check.fails("n must be a non-negative exact integer", function() sm.randperm(-1, key) end)
check.fails("requires a random generator or key", function() sm.randperm(3, nil) end)
check.fails("unknown randperm option", function() sm.randperm(3, key, { bogus = true }) end)

local logits = sm.tensor({ 0, 0, 0, 0, 0, 0 }, { 1, 2, 3 }, { requires_grad = true })
local loss = sm.nn.CTCLoss()(logits, { { 2 } })
assert(math.abs(loss:get() - math.log(3)) < 1e-6)
local loss2 = sm.nn.CTCLoss(1)(logits, { { 2 } })
assert(math.abs(loss2:get() - math.log(3)) < 1e-6)
loss:backward()
check.tensor(logits.grad, { 1, 2, 3 }, { 0, -1 / 3, 1 / 3, 0, -1 / 3, 1 / 3 }, 1e-6)
check.fails("blank must be a positive exact integer", function() sm.nn.CTCLoss(0) end)
print("PASS randperm, CTCLoss module, gradients, validation")
