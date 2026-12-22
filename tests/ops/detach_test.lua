-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local source = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, { requires_grad = true })
local transposed = source:transpose(1, 2)
local detached, allocations = check.allocations(sm.detach, transposed)
assert(allocations == 0 and detached ~= transposed)
assert(source:requires_grad() and transposed:requires_grad() and not detached:requires_grad())
assert(detached:device() == source:device() and detached:dtype() == source:dtype())
assert(detached:strides()[1] == 1 and detached:strides()[2] == 3)
detached:set_(17, 3, 2)
assert(source:get(2, 3) == 17 and source:version() == 1 and detached:version() == 1)

local snapshot = detached:clone()
sm.no_grad(source.set_, source, 21, 2, 3)
assert(detached:get(3, 2) == 21 and detached:version() == 2)
assert(snapshot:get(3, 2) == 17 and snapshot:version() == 0 and not snapshot:requires_grad())

local x = sm.tensor({ 2, 3 }, nil, { requires_grad = true })
local loss = (x * x):sum()
x:detach():set_(4, 1)
check.fails("mul saved input 1 was modified in place", function() loss:backward() end)
assert(x.grad == nil)

local y = sm.tensor({ 2, 3 }, nil, { requires_grad = true })
local detached_leaf = (y * y):detach():requires_grad_()
detached_leaf:sum():backward()
check.tensor(detached_leaf.grad, { 2 }, { 1, 1 })
assert(y.grad == nil and y:requires_grad())

local function loss_with_stop(value)
    return (value * value:detach()):sum()
end
local arg = sm.tensor({ 2, 3 })
check.tensor(sm.grad(loss_with_stop)(arg), { 2 }, { 2, 3 })
check.tensor(sm.grad(sm.jit(loss_with_stop))(arg), { 2 }, { 2, 3 })
local compiled_detach = sm.jit(function(value) return value:transpose(1, 2):detach() end)
local alias = compiled_detach(source)
assert(not alias:requires_grad() and alias:strides()[1] == 1)
alias:set_(15, 2, 1)
assert(source:get(1, 2) == 15 and alias:version() == source:version())

local expanded = sm.tensor({ 2 }, { 1 }):expand({ 4 }):detach()
check.fails("overlapping tensor view", function() expanded:set_(3, 1) end)
assert(not sm.indices({ 1 }):detach():requires_grad())
