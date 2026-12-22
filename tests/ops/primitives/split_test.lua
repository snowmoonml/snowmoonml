-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local x = sm.arange(1, 11, { device = device, dtype = "float32" }):reshape({ 5, 2 })
local sections, allocated = check.allocations(sm.split, x, 2)
assert(#sections == 3 and allocated == 0)
check.tensor(sections[1], { 2, 2 }, { 1, 2, 3, 4 })
check.tensor(sections[2], { 2, 2 }, { 5, 6, 7, 8 })
check.tensor(sections[3], { 1, 2 }, { 9, 10 })
sections[1]:set_(99, 1, 2)
assert(x:get(1, 2) == 99 and x:version() == 1 and sections[3]:version() == 1)

local strided = x:transpose(1, 2):requires_grad_()
local explicit = strided:split({ 1, 0, 4 }, 2)
check.tensor(explicit[1], { 2, 1 }, { 1, 99 })
check.tensor(explicit[2], { 2, 0 }, {})
check.tensor(explicit[3], { 2, 4 }, { 3, 5, 7, 9, 4, 6, 8, 10 })
local objective = 2 * explicit[1]:sum() + 3 * explicit[3]:sum()
objective:backward()
check.tensor(strided.grad, { 2, 5 }, { 2, 3, 3, 3, 3, 2, 3, 3, 3, 3 })

local chunks = x:chunk(3)
assert(#chunks == 3)
check.tensor(chunks[1], { 2, 2 }, { 1, 99, 3, 4 })
check.tensor(chunks[2], { 2, 2 }, { 5, 6, 7, 8 })
check.tensor(chunks[3], { 1, 2 }, { 9, 10 })
local scalar_parts = sm.chunk(x, 7)
assert(#scalar_parts == 7)
check.tensor(scalar_parts[5], { 1, 2 }, { 9, 10 })
check.tensor(scalar_parts[6], { 0, 2 }, {})
check.tensor(scalar_parts[7], { 0, 2 }, {})

local empty = sm.zeros({ 0, 2 }, { device = device })
local empty_chunks = empty:chunk(3)
assert(#empty_chunks == 3)
for _, part in ipairs(empty_chunks) do check.tensor(part, { 0, 2 }, {}) end
assert(#empty:split(2) == 1 and #empty:split({}) == 0)
local compiled = sm.jit(function(input)
    local parts = input:split({ 2, 3 }, 2)
    return parts[2], parts[1]
end)
local right, left = compiled(strided)
check.tensor(right, { 2, 3 }, { 5, 7, 9, 6, 8, 10 })
check.tensor(left, { 2, 2 }, { 1, 3, 99, 4 })
check.fails("sum to the axis extent", function() x:split({ 1, 3 }) end)
check.fails("non-negative integers", function() x:split({ 2, -1, 4 }) end)
check.fails("split size", function() x:split(0) end)
check.fails("chunk count", function() x:chunk(0) end)

print("PASS " .. device .. " split and exact-count chunks as aliased views, including gradients and JIT")
