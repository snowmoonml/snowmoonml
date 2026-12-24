-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function assert_stale(label, forward, slot)
    local a = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }):requires_grad_()
    local b = sm.tensor({ 4, 3, 2, 1 }, { 2, 2 }):requires_grad_()
    local output = forward(a, b)
    local saved = slot == 1 and a or slot == 2 and b or output
    local index = {}
    for axis = 1, #saved:shape() do index[axis] = 1 end
    sm.no_grad(function() saved:set_(0, unpack(index)) end)
    check.fails(label .. " saved " .. (slot and ("input " .. slot) or "output"), function()
        output:sum():backward()
    end)
    assert(a.grad == nil and b.grad == nil, "failed backward changed leaf gradients")
end

for _, name in ipairs({ "mul", "div", "pow", "minimum", "maximum", "matmul" }) do
    assert_stale(name, sm[name], 1)
    assert_stale(name, sm[name], 2)
end
for _, name in ipairs({ "log", "abs", "erf" }) do
    assert_stale(name, function(a) return sm[name](a) end, 1)
end
for _, name in ipairs({ "exp", "sqrt", "tanh" }) do
    assert_stale(name, function(a) return sm[name](a) end)
end
assert_stale("pow", sm.pow)
assert_stale("max", function(a) return a:max(2) end, 1)
assert_stale("max", function(a) return a:max(2) end)
assert_stale("where", function(a, b) return sm.where(a, b, 0) end, 1)
assert_stale("ctc_loss", function(a) return sm.nn.ctc_loss(a:reshape({ 1, 2, 2 }), { { 2 } }) end, 1)

do
    local failed = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }):requires_grad_()
    local objective = failed:log():sum()
    local version = failed:version()
    check.fails("shapes cannot broadcast", function()
        sm.no_grad(function() failed:add_(sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })) end)
    end)
    assert(failed:version() == version, "failed in-place operation bumped the version")
    objective:backward()
    check.tensor(failed.grad, { 2, 2 }, { 1, 0.5, 1 / 3, 0.25, }, 1e-6)

    local parameter = sm.tensor({ 2 }, {}, { requires_grad = true })
    local optimizer = sm.optim.SGD({ parameter }, { lr = 0.1 })
    local scheduled = (parameter * parameter):sum()
    scheduled:backward(nil, { retain_graph = true })
    assert(parameter.grad:get() == 4)
    optimizer:step()
    check.fails("mul saved input 1 was modified in place", function() scheduled:backward() end)
    assert(math.abs(parameter:get() - 1.6) < 1e-6)
end
print("PASS saved input and output version checks")
