-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }
local shape = { 2, 2 }
local zero = sm.zeros(shape, options)
local one = sm.ones(shape, options)
local full = sm.full(shape, 1, options)
shape[1] = 5
for _, value in ipairs({ zero, one, full }) do
    assert(value:dtype() == "float32" and value:device() == device)
    assert(value:version() == 0 and not value:requires_grad())
end
check.tensor(zero:to("cpu"), { 2, 2 }, { 0, 0, 0, 0 })
check.tensor(one:to("cpu"), { 2, 2 }, { 1, 1, 1, 1 })
check.tensor(full:to("cpu"), { 2, 2 }, { 1, 1, 1, 1 })
full:set_(3, 1, 1)
assert(one:get(1, 1) == 1)
assert(sm.full({}, 0.25, options):get() == 0.25)
check.tensor(sm.ones({ 2, 0, 3 }, options), { 2, 0, 3 }, {})
assert(sm.full({}, 4):device() == "cpu")
assert(1 / zero:get(1, 1) == math.huge)
assert(1 / sm.full({}, -1 / math.huge, options):get() == -math.huge)

local bf16 = { device = device, dtype = "bfloat16" }
local rounded = sm.full({ 2 }, 1.003, bf16)
assert(rounded:dtype() == "bfloat16")
check.tensor(rounded:to("cpu"), { 2 }, { 1, 1 })
assert(1 / sm.full({}, -1 / math.huge, bf16):get() == -math.huge)
local nan = sm.full({}, 0 / 0, bf16):get()
assert(nan ~= nan)

local int32 = { device = device, dtype = "int32" }
local int64 = { device = device, dtype = "int64" }
local narrow = sm.full({ 2 }, -2147483648, int32)
local wide = sm.full({ 2 }, 9007199254740993LL, int64)
assert(narrow:dtype() == "int32" and wide:dtype() == "int64")
check.tensor(narrow:to("cpu"), { 2 }, { -2147483648, -2147483648 })
check.tensor(wide:to("cpu"), { 2 }, { 9007199254740993LL, 9007199254740993LL })
assert(sm.zeros({}, int64):get() == 0LL)
assert(sm.ones({}, int32):get() == 1)

local leaf = sm.full({ 2, 2 }, 0.25, { device = device, requires_grad = true })
assert(leaf:requires_grad())
local loss = (leaf * leaf):sum()
loss:backward()
check.tensor(leaf.grad:to("cpu"), { 2, 2 }, { 0.5, 0.5, 0.5, 0.5 })
assert(not sm.ones({}, { device = device, requires_grad = false }):requires_grad())

check.fails("exact int32 value", function() sm.full({ 0 }, 0.5, int32) end)
check.fails("exact int32 value", function() sm.full({ 1 }, 2^31, int32) end)
check.fails("exact int64 value", function() sm.full({ 1 }, 2^53, int64) end)
check.fails("fill value must be a number", function() sm.full({ 0 }, 1LL, options) end)
check.fails("fill value must be a number", function() sm.full({ 1 }, "1", options) end)
check.fails("integer tensors cannot require gradients",
    function() sm.ones({}, { device = device, dtype = "int64", requires_grad = true }) end)
check.fails("requires_grad must be a boolean", function() sm.ones({}, { requires_grad = 1 }) end)
check.fails("unknown tensor option", function() sm.zeros({ 1 }, { type = "float32" }) end)
check.fails("tensor options must be a table", function() sm.ones({ 1 }, false) end)
check.fails("dense numeric array", function() sm.zeros({ [1] = 1, [3] = 3 }) end)
check.fails("non-negative integers", function() sm.ones({ -1 }) end)

print("PASS " .. device .. " constant tensor creation, exact integer fills, and leaf gradients")
