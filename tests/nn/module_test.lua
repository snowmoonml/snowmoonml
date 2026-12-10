local sm = require("snowmoon")
local check = require("tests.check")

local parameter = sm.tensor({ 3 }):requires_grad_()
local child = sm.nn.Module(function(_, x) return x * parameter end, { parameter })
local parent = sm.nn.Module(function(_, x) return child(x) + child(x) end, { parameter }, { child, child })
local parameters = parent:parameters()
assert(#parameters == 1 and parameters[1] == parameter)
parameters[1] = nil
assert(parent:parameters()[1] == parameter)
check.tensor(parent(sm.tensor({ 2 })), { 1 }, { 12 })
parent(sm.tensor({ 2 })):backward()
check.tensor(parameter.grad, { 1 }, { 4 })
check.fails("invalid entry in children", function() sm.nn.Module(function() end, nil, { {} }) end)
