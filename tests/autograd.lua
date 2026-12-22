-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function scalar(value)
    return sm.tensor({ value }, {})
end

local a = sm.tensor({ 2 }, {}, { requires_grad = true })
local b = scalar(3):requires_grad_()
local loss = a * b + a
assert(loss:get() == 8 and loss:requires_grad())
loss:backward(nil, { retain_graph = true })
assert(a.grad:get() == 4 and b.grad:get() == 2 and loss.grad == nil)
loss:backward()
assert(a.grad:get() == 8 and b.grad:get() == 4)

local differentiate = sm.grad(function(x, y) return x * y + x end)
local da, db = differentiate(a, b)
assert(da:get() == 4 and db:get() == 2 and a.grad:get() == 8 and b.grad:get() == 4)
da, db = differentiate(a, a)
assert(da:get() == 3 and db:get() == 2)
local missing = sm.grad(function() return scalar(5) end)(a)
assert(missing:get() == 0)
assert(sm.grad(function(x) return x end)(a):get() == 1)
check.fails("scalar tensor", function() sm.grad(function() return sm.tensor({ 1, 2 }) end)(a) end)
check.fails("tensor arguments", function() differentiate(a, 3) end)
assert(sm.grad(sm.grad(function(x) return x * x end))(a):get() == 2)

a:zero_grad()
assert(a.grad == nil)
local square = a * a
square:backward()
assert(a.grad:get() == 4)
check.fails("only supports leaf", function() square:requires_grad_(false) end)
check.fails("require no_grad", function() a:set_(5) end)
check.fails("require no_grad", function() square:mul_(2) end)
check.fails("require no_grad", function() scalar(3):add_(a) end)
assert(a:get() == 2 and a:version() == 0)

local detached, hole, tail = sm.no_grad(function(x)
    assert(not sm.no_grad(function() return x * 3 end):requires_grad())
    return x * 2, nil, 9
end, a)
assert(detached:get() == 4 and not detached:requires_grad() and hole == nil and tail == 9)
check.fails("tracks gradients", function() detached:backward() end)
check.fails("scope failure", function() sm.no_grad(function() error("scope failure") end) end)
check.fails("transform failure", function() sm.grad(function() error("transform failure") end)(a) end)
assert((2 * a):requires_grad())
assert(sm.no_grad(differentiate, a, b):get() == 4)
assert(sm.grad(function(x) return sm.no_grad(function() return x * 3 end) end)(a):get() == 0)

local worker = coroutine.create(function()
    sm.no_grad(function()
        coroutine.yield((a * 2):requires_grad())
        assert(not (a * 3):requires_grad())
    end)
    assert((a * 3):requires_grad())
end)
local resumed, recording = coroutine.resume(worker)
assert(resumed and recording == false and (a * 2):requires_grad())
assert(coroutine.resume(worker))

-- Updating a view changes the saved input's shared storage version.
local tracked = sm.tensor({ 2, 3 }, { 1, 2 }, { requires_grad = true })
local constant = sm.tensor({ 3, 4 }, { 1, 2 })
local stale = (tracked * constant):sum() + b
local constant_view = constant:transpose(1, 2)
constant_view:set_(99, 1, 1)
local previous_b = b.grad
check.fails("mul saved input 2 was modified in place", function() stale:backward() end)
assert(tracked.grad == nil and b.grad == previous_b)

local output = a:exp()
sm.no_grad(function() output:set_(0) end)
check.fails("exp saved output was modified in place", function() output:backward() end)
assert(a.grad:get() == 4)

-- Addition needs shapes only. A multiplication with one tracked input saves the other input.
local independent = a * scalar(3) + a
sm.no_grad(function() a:add_(5) end)
a:zero_grad()
independent:backward()
assert(a:get() == 7 and a.grad:get() == 4)

local seed_base = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 2 })
local seed = seed_base:transpose(1, 2)
local source = sm.tensor({ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, { 2, 2, 3 }):requires_grad_()
local reduced = source:sum(2)
check.fails("explicit gradient", function() reduced:backward() end)
check.fails("must match the result shape", function() reduced:backward(seed_base) end)
reduced:backward(seed)
check.tensor(source.grad, { 2, 2, 3 }, { 1, 3, 5, 1, 3, 5, 2, 4, 6, 2, 4, 6 })
seed_base:set_(50, 1, 1)
assert(source.grad:get(1, 1, 1) == 1)

local function deep_graph()
    local leaf = scalar(0):requires_grad_()
    local weak = setmetatable({}, { __mode = "k" })
    local result = leaf
    for index = 1, 4096 do
        result = result + 1
        weak[result] = true
    end
    collectgarbage("collect")
    assert(result:get() == 4096)
    result:backward()
    assert(leaf.grad:get() == 1)
    return weak, leaf
end

local dropped, leaf = deep_graph()
collectgarbage("collect")
assert(next(dropped) == nil and leaf.grad:get() == 1, "discarded graph kept intermediate tensors alive")

print("PASS autograd entry points, shared gradients, no_grad scopes, version checks, and graph lifetime")
