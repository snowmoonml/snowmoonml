-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local init = sm.nn.init

local constant = sm.zeros({ 2, 3 })
assert(init.constant_(constant, 2.5) == constant)
check.tensor(constant, { 2, 3 }, { 2.5, 2.5, 2.5, 2.5, 2.5, 2.5 })
init.zeros_(constant)
check.tensor(constant, { 2, 3 }, { 0, 0, 0, 0, 0, 0 })
init.ones_(constant)
check.tensor(constant, { 2, 3 }, { 1, 1, 1, 1, 1, 1 })

local first = init.normal_(sm.zeros({ 4, 3 }), { seed = 71, mean = 1, std = 0.5 })
local repeated = init.normal_(sm.zeros({ 4, 3 }), { seed = 71, mean = 1, std = 0.5 })
assert((first - repeated):abs():max():get() == 0)
assert(math.abs(first:mean():get() - 1) < 1.5)
local generator = sm.random.generator(71)
local generated = init.normal_(sm.zeros({ 4, 3 }), { generator = generator })
assert((generated - sm.randn({ 4, 3 }, sm.random.generator(71))):abs():max():get() == 0)

local uniform = init.uniform_(sm.zeros({ 5 }), { seed = 5, low = 2, high = 3 })
assert(uniform:min():get() >= 2 and uniform:max():get() < 3)
local low_high = init.uniform_(sm.zeros({ 4 }), { seed = 5, low = -1, high = 1 })
assert(low_high:min():get() >= -1 and low_high:max():get() <= 1)

local truncated = init.trunc_normal_(sm.zeros({ 32, 8 }), {
    seed = 9, mean = 0.5, std = 0.1, a = -1, b = 1,
})
assert(truncated:min():get() >= 0.4 and truncated:max():get() <= 0.6)
local key = sm.random.key(17)
local bounded = init.trunc_normal_(sm.zeros({ 6 }), { source = key, a = 0, b = 1 })
assert(bounded:min():get() >= 0 and bounded:max():get() <= 1)
local fixed = init.trunc_normal_(sm.zeros({ 3 }), { seed = 1, mean = 2, std = 0 })
check.tensor(fixed, { 3 }, { 2, 2, 2 })

local leaf = sm.zeros({ 2, 2 }):requires_grad_()
local before = leaf:version()
assert(init.normal_(leaf, { seed = 1 }) == leaf)
assert(leaf:requires_grad() and leaf:version() == before + 1)
local old_loss = (leaf * leaf):sum()
init.uniform_(leaf, { seed = 2 })
check.fails("modified in place", function() old_loss:backward() end)

local bf16 = init.normal_(sm.zeros({ 2 }, { dtype = "bfloat16" }), { seed = 3 })
assert(bf16:dtype() == "bfloat16")

check.fails("floating-point", function() init.normal_(sm.indices({ 1, 2 }), { seed = 1 }) end)
check.fails("unknown normal_ option", function() init.normal_(sm.zeros({ 2 }), { bad = 1 }) end)
check.fails("non-negative", function() init.normal_(sm.zeros({ 2 }), { std = -1 }) end)
check.fails("low cannot exceed high", function() init.uniform_(sm.zeros({ 2 }), { low = 2, high = 1 }) end)
check.fails("a cannot exceed b", function() init.trunc_normal_(sm.zeros({ 2 }), { a = 2, b = 1 }) end)
check.fails("accepts either seed or source", function()
    init.normal_(sm.zeros({ 2 }), { seed = 1, generator = sm.random.generator(2) })
end)
print("PASS normal_, uniform_, constant_, zeros_, ones_, and trunc_normal_ initializers")
