-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local device = sm.tensor({}):device()

local function bool(values, shape)
    return sm.tensor(values, shape, { device = device, dtype = "bool" })
end

local mask = bool({ true, false, true, true }, { 2, 2 }):transpose(1, 2)
assert(mask:dtype() == "bool" and mask:any():get() == true and mask:all():get() == false)
check.tensor(mask:all(2, true):to("cpu"), { 2, 1 }, { true, false })
check.tensor(mask:clone({ memory_format = "contiguous" }):to("cpu"), { 2, 2 }, { true, true, false, true })
local copied = sm.zeros({ 2, 2 }, { device = device, dtype = "bool" })
copied:transpose(1, 2):copy_(mask)
check.tensor(copied:to("cpu"), { 2, 2 }, { true, false, true, true })
copied:set_(false, 2, 2)
assert(copied:get(2, 2) == false)
check.tensor(sm.concat({ mask, copied }, 1):to("cpu"), { 4, 2 },
    { true, true, false, true, true, false, true, false })
check.tensor(mask:cast("int64"):to("cpu"), { 2, 2 }, { 1, 1, 0, 1 })
check.fails("boolean tensors cannot require gradients", function() mask:requires_grad_() end)
check.fails("does not support boolean", function() return mask + 1 end)
check.fails("arange does not support boolean", function() sm.arange(2, { dtype = "bool" }) end)

local x = sm.tensor({ -0.0, 0 / 0, math.huge, -math.huge, 3, -2 }, { 2, 3 }, { device = device }):requires_grad_()
local finite = x:isfinite()
check.tensor(finite:to("cpu"), { 2, 3 }, { true, false, false, false, true, true })
check.tensor(x:isnan():to("cpu"), { 2, 3 }, { false, true, false, false, false, false })
check.tensor(x:isinf():to("cpu"), { 2, 3 }, { false, false, true, true, false, false })
check.tensor(x:cast("bool"):to("cpu"), { 2, 3 }, { false, true, true, true, true, true })
local cleaned = sm.where(finite, x, 0)
cleaned:sum():backward()
check.tensor(x.grad:to("cpu"), { 2, 3 }, { 1, 0, 0, 0, 1, 1 })
assert(not finite:requires_grad())
assert(sm.zeros({ 0, 3 }, { device = device, dtype = "bool" }):all():get() == true)
assert(sm.zeros({ 0, 3 }, { device = device }):any():get() == false)
check.tensor(sm.zeros({ 0, 3 }, { device = device }):all(1):to("cpu"), { 3 }, { true, true, true })
assert(sm.tensor({ -0.0 }, nil, { device = device, dtype = "bfloat16" }):any():get() == false)
assert(sm.indices({ 9007199254740993LL }, nil, { dtype = "int64", device = device }):isfinite():all():get())

local compiled = sm.jit(function(input) return sm.where(input:isfinite(), input, 0) + 1 end)
check.tensor(compiled(x:detach()):to("cpu"), { 2, 3 }, { 1, 1, 1, 1, 4, -1 })
print("PASS " .. device .. " boolean tensors, finite predicates, logical reductions, mask gradients, and JIT")
