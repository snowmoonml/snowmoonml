-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")

local weights = sm.tensor({ 0.2, 0.3, 0.5 }, { 3 })
local a = sm.multinomial(weights, sm.random.generator(17), { samples = 4 })
local b = sm.categorical(weights, sm.random.generator(17), { samples = 4 })
assert(a:shape()[1] == 4 and #a:shape() == 1)
local ta, tb = a:to_table({ flat = true }), b:to_table({ flat = true })
for index = 1, #ta do assert(ta[index] == tb[index]) end
local c = sm.random.multinomial(weights, sm.random.generator(17), { samples = 4 })
local tc = c:to_table({ flat = true })
for index = 1, #ta do assert(ta[index] == tc[index]) end
print("PASS multinomial aliases match categorical sampling")
