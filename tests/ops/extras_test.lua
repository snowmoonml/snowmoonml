-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }
local values = sm.tensor({ -1, 0, 1.5 }, nil, options)

check.tensor(sm.gt(values, 0), { 3 }, { 0, 0, 1 })
check.tensor(sm.ge(values, 0), { 3 }, { 0, 1, 1 })
check.tensor(sm.ne(values, 0), { 3 }, { 1, 0, 1 })
check.tensor(values:gt(-0.5), { 3 }, { 0, 1, 1 })
check.tensor(sm.gt(0, values), { 3 }, { 1, 0, 0 })
check.tensor(sm.ge(1.5, values), { 3 }, { 1, 1, 1 })
local nan = 0 / 0
assert(sm.ne(sm.tensor({ nan, 1 }, nil, options), nan):get(1) == 1)
assert(not sm.gt(values:requires_grad_(), 0):requires_grad())

local integer_ids = sm.tensor({ 1, 2, 3 }, nil, { device = device, dtype = "int32" })
check.tensor(integer_ids:eq(2), { 3 }, { 0, 1, 0 })
check.tensor(integer_ids:gt(1), { 3 }, { 0, 1, 1 })
check.tensor(integer_ids:le(2), { 3 }, { 1, 1, 0 })
check.tensor(sm.ne(integer_ids, 2), { 3 }, { 1, 0, 1 })
check.tensor(sm.lt(2, integer_ids), { 3 }, { 0, 0, 1 })
local bool_mask = sm.tensor({ true, false, true }, nil, { device = device, dtype = "bool" })
check.tensor(bool_mask:eq(true), { 3 }, { 1, 0, 1 })
check.tensor(bool_mask:ne(false), { 3 }, { 1, 0, 1 })
check.tensor(bool_mask:gt(false), { 3 }, { 1, 0, 1 })
local wide_ids = sm.tensor({ 9007199254740991, 9007199254740990 }, nil,
    { device = device, dtype = "int64" })
check.tensor(sm.eq(wide_ids, 9007199254740991), { 2 }, { 1, 0 })
check.tensor(sm.ne(wide_ids, 9007199254740990), { 2 }, { 1, 0 })
local int_compiled = sm.jit(function(t) return t:gt(1) end)
check.tensor(int_compiled(integer_ids), { 3 }, { 0, 1, 1 })

local x = sm.tensor({ -2, -0.5, 0, 0.5, 2 }, nil, options)
check.tensor(sm.clamp(x, -1, 1), { 5 }, { -1, -0.5, 0, 0.5, 1 })
check.tensor(sm.clip(x, 0, nil), { 5 }, { 0, 0, 0, 0.5, 2 })
check.tensor(sm.clamp(x, nil, 0), { 5 }, { -2, -0.5, 0, 0, 0 })
check.tensor(x:clamp(-0.5, 2), { 5 }, { -0.5, -0.5, 0, 0.5, 2 })
check.tensor(sm.clamp(sm.tensor({ -3, 0, 3 }, nil, options), sm.tensor({ -1, 0, 1 }, nil, options), 1),
    { 3 }, { -1, 0, 1 })

local smooth = sm.tensor({ -2, -0.5, 0.25, 0.5, 2 }, nil, options)
check.gradient(function(t) return sm.clamp(t, -1, 1) end, { smooth })
local bounded = smooth:clone():requires_grad_()
local lower = sm.tensor({ -1, 0, 0, 0, 0 }, nil, options):requires_grad_()
local upper = sm.tensor({ 1, 1, 1, 1, 1 }, nil, options):requires_grad_()
sm.clamp(bounded, lower, upper):sum():backward()
check.tensor(bounded.grad, { 5 }, { 0, 0, 1, 1, 0 })
check.tensor(lower.grad, { 5 }, { 1, 1, 0, 0, 0 })
check.tensor(upper.grad, { 5 }, { 0, 0, 0, 0, 1 })

local edge = sm.tensor({ -1, 0, 1 }, nil, options):requires_grad_()
sm.clamp(edge, -1, 1):sum():backward()
check.tensor(edge.grad, { 3 }, { 0, 1, 0 })
local edge_input = sm.tensor({ -1, 0, 1 }, nil, options):requires_grad_()
local edge_lower = sm.tensor({ -1, -1, -1 }, nil, options):requires_grad_()
local edge_upper = sm.tensor({ 1, 1, 1 }, nil, options):requires_grad_()
sm.clamp(edge_input, edge_lower, edge_upper):sum():backward()
check.tensor(edge_input.grad, { 3 }, { 0.5, 1, 0.5 })
check.tensor(edge_lower.grad, { 3 }, { 0.5, 0, 0 })
check.tensor(edge_upper.grad, { 3 }, { 0, 0, 0.5 })

check.tensor(sm.square(sm.tensor({ 1, 2, 3 }, nil, options)), { 3 }, { 1, 4, 9 })
check.tensor(sm.rsqrt(sm.tensor({ 1, 4, 16 }, nil, options)), { 3 }, { 1, 0.5, 0.25 })
check.gradient(function(t) return sm.square(t):sum() end, { smooth })
check.gradient(function(t) return sm.rsqrt(t):sum() end, { sm.tensor({ 0.5, 1, 2 }, nil, options) })

check.fails("minimum cannot exceed maximum", function() sm.clamp(x, 1, -1) end)
check.fails("minimum or maximum", function() sm.clamp(x, nil, nil) end)
check.fails("must not be NaN", function() sm.clamp(x, nan) end)
check.fails("number or tensor", function() sm.clamp(x, "0") end)
check.fails("expects a tensor", function() sm.clamp(1, 0, 1) end)

local compiled = sm.jit(function(t)
    return sm.gt(t, 0) + sm.ge(t, 1) + sm.ne(t, 0) + sm.clamp(t, -1, 1) + sm.square(t) + sm.rsqrt(t + 3)
end)
local input = sm.tensor({ -2, -0.5, 0, 0.5, 2 }, nil, options)
local direct = sm.gt(input, 0) + sm.ge(input, 1) + sm.ne(input, 0) + sm.clamp(input, -1, 1)
    + sm.square(input) + sm.rsqrt(input + 3)
assert((compiled(input) - direct):abs():max():get() < 1e-6)
print("PASS " .. device .. " comparisons, clamp, square, rsqrt, gradients, and JIT")
