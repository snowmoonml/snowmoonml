-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }
local v = sm.tensor({ 0.5, -1, 2, 4 }, { 2, 2 }, options):transpose(1, 2):requires_grad_()
local x = sm.tensor({ 1, 2, -3 }, nil, options)
local indices = sm.indices({ 3, 1, 2 }, nil, options)
local function selected(input, gather_ids)
    local picked = sm.gather(input, 1, gather_ids)
    return picked * picked
end

assert(sm.testing.gradcheck(function(value) return value * value end, { v }))
assert(sm.testing.gradcheck(selected, { x, indices }))
assert(sm.testing.gradcheck(function(left, right) return left * right end, { x, x:clone() }, { argnums = { 2 } }))
assert(sm.testing.gradcheck(function(value) return value * value end, { sm.zeros({ 2, 0 }, options) }))
assert(v:version() == 0 and v.grad == nil and v:requires_grad())
check.fails("overlapping", function()
    sm.testing.gradcheck(function(value) return value end, { x:slice(1, 1, 1):expand({ 4 }) })
end)
check.fails("share storage", function() sm.testing.gradcheck(function(a, b) return a * b end, { x, x:detach() }) end)
check.fails("modified input 1", function()
    sm.testing.gradcheck(function(value)
        sm.no_grad(value.add_, value, 1)
        return value * 2
    end, { x })
end)
assert(x:get(1) == 1 and x:version() == 0)

-- The all-ones pullback agrees for this wrong rule. Individual output seeds expose it.
local swapped = sm.custom_gradient(function(input) return input * 1 end, function(_, g)
    return sm.gather(g, 1, indices)
end)
check.fails("input 1 element 1, output element 1", function() sm.testing.gradcheck(swapped, { x }) end)
local bad_zero = sm.custom_gradient(function(input) return input * 1 end, function(_, g) return g + 1 end)
check.fails("zero cotangent", function() sm.testing.gradcheck(bad_zero, { x }) end)
local wrong_shape = sm.register_op("test::wrong_gradient_shape", {
    forward = { [device] = function(_, input) return input * 2 end },
    backward = function(_, g) return g:sum() end,
})
check.fails("must match the input shape", function() sm.testing.opcheck(wrong_shape, { x }) end)
local wrong_alias = sm.register_op("test::wrong_output_alias", {
    forward = { [device] = function(_, input) return input:detach() end },
})
check.fails("undeclared input alias", function() sm.testing.opcheck(wrong_alias, { x }) end)
print("PASS " .. device .. " public gradient and custom operator checks, diagnostics, and input isolation")
