local sm = require("snowmoon")
local check = require("tests.check")

local targets = sm.tensor({ 2, 1, 1, 2 }, { 2, 2 }):select(2, 2)
local logits = sm.tensor({ 0, 0, 0, 0 }, { 2, 2 }):requires_grad_()
local loss = sm.nn.cross_entropy(logits, targets)
check.tensor(loss, {}, { math.log(2) }, 1e-6)
loss:backward()
check.tensor(logits.grad, { 2, 2 }, { -0.25, 0.25, 0.25, -0.25 }, 1e-6)

local large = sm.tensor({ 10000, 9999 }, { 1, 2 })
check.tensor(sm.nn.cross_entropy(large, sm.tensor({ 1 })), {}, { math.log(1 + math.exp(-1)) }, 1e-6)
check.gradient(function(x) return sm.nn.cross_entropy(x, targets) end,
    { sm.tensor({ 1, 0.2, -0.5, 1.5 }, { 2, 2 }) })
check.fails("class out of range", function() sm.nn.cross_entropy(large, sm.tensor({ 1.5 })) end)
check.fails("class out of range", function() sm.nn.cross_entropy(large, sm.tensor({ 0 })) end)
check.fails("one target per sample", function() sm.nn.cross_entropy(large, targets) end)
