-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local function tensor(values)
    return sm.tensor(values, nil, { device = device })
end

local a, b, c = tensor({ 1, -0.5 }), tensor({ 2, 0.25 }), tensor({ 4, 5 })
local ra, rb, rc = a:clone(), b:clone(), c:clone()
local groups = { { params = { a, c } }, { params = { b }, weight_decay = 0, lr = 0.02, beta2 = 0.9 } }
local optimizer = sm.optim.AdamW(groups, { lr = 0.01, weight_decay = 0.2 })
local first = sm.optim.AdamW({ ra, rc }, { lr = 0.01, weight_decay = 0.2 })
local second = sm.optim.AdamW({ rb }, { lr = 0.02, weight_decay = 0, beta2 = 0.9 })

groups[2].lr, groups[1].params[1] = 0, b
local list = optimizer:parameters()
assert(#list == 3 and list[1] == a and list[2] == c and list[3] == b)

local function equal(actual, expected)
    local a_host, b_host = actual:to("cpu"):to_table(), expected:to("cpu"):to_table()
    for i, value in ipairs(b_host) do assert(value == a_host[i], "grouped update differs from independent optimizer") end
end

local function step(update, rate)
    a.grad = tensor({ update / 7, -0.3 })
    b.grad = tensor({ -0.25, update / 9 })
    ra.grad, rb.grad = a.grad, b.grad
    optimizer:step(rate)
    first:step(rate)
    second:step()
    equal(a, ra)
    equal(b, rb)
    equal(c, rc)

    local saved = optimizer:state_dict()
    assert(saved.states[2] == false and c:version() == 0)
    for i, expected in pairs({ [1] = first:state_dict().states[1], [3] = second:state_dict().states[1] }) do
        assert(saved.states[i].step == update and saved.states[i].step == expected.step)
        equal(saved.states[i].first, expected.first)
        equal(saved.states[i].second, expected.second)
    end
end

step(1)
step(2, 0.03)
local saved = optimizer:state_dict()
assert(saved.groups[1].count == 2 and saved.groups[1].uses_default_lr)
assert(saved.groups[2].settings.lr == 0.02 and saved.groups[2].settings.weight_decay == 0
    and saved.groups[2].settings.beta2 == 0.9 and not saved.groups[2].uses_default_lr)

local version = a:version()
b.grad = tensor({ 0 })
check.fails("gradient shape", function() optimizer:step() end)
assert(a:version() == version and optimizer:state_dict().states[1].step == 2)
saved.groups[2].settings.lr = 0.05
check.fails("optimizer group 2 setting mismatch: lr", function() optimizer:load_state_dict(saved) end)
saved.groups[2].settings.lr = 0.02
saved.groups[2].count = 2
check.fails("optimizer group 2 parameter count mismatch", function() optimizer:load_state_dict(saved) end)
step(3, 0.015)

check.fails("optimizer parameter appears more than once", function()
    sm.optim.AdamW({ { params = { a } }, { params = { a } } })
end)
check.fails("optimizer parameter groups share storage", function()
    sm.optim.AdamW({ { params = { a } }, { params = { a:detach() } } })
end)
check.fails("betas must be below 1", function() sm.optim.AdamW({ { params = { a }, beta2 = 1 } }) end)
check.fails("optimizer groups require a params array", function() sm.optim.AdamW({ { lr = 0.1 } }) end)
check.fails("optimizer groups require a params array", function() sm.optim.AdamW({ { params = { a } }, b }) end)
check.fails("optimizer expects a dense parameter array", function() sm.optim.AdamW({ { params = { [2] = a } } }) end)

local x, y = tensor({ 1 }), tensor({ 1 })
x.grad, y.grad = tensor({ 1 }), tensor({ 1 })
sm.optim.SGD({ { params = { x } }, { params = { y }, lr = 0.5 } }, { lr = 0.125 }):step(0.25)
check.tensor(x, { 1 }, { 0.75 })
check.tensor(y, { 1 }, { 0.5 })
print("PASS " .. device .. " grouped AdamW matches separate optimizers exactly, including both moments and step counts")
