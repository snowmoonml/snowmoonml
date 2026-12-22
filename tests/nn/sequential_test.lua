-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local nn = sm.nn
local check = require("tests.check")

local device = arg[1] or "cpu"
local model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(16, 8, { seed = 1, device = device }),
    nn.ReLU(),
    nn.Linear(8, 2, { seed = 2, device = device })
)
local input = sm.randn({ 3, 4, 2, 2 }, sm.random.generator(1), { device = device })
local output = model(input)
assert(output:shape()[1] == 3 and output:shape()[2] == 2)
local names = {}
for name in model:named_parameters() do names[#names + 1] = name end
assert(#names == 4 and names[1] == "2.weight" and names[2] == "2.bias"
    and names[3] == "4.weight" and names[4] == "4.bias")
assert(#model:parameters() == 4)

local targets = sm.indices({ 1, 2, 1 }, { 3 }, { device = device })
local loss = nn.cross_entropy(output, targets)
loss:backward()
for _, parameter in ipairs(model:parameters()) do
    assert(parameter.grad ~= nil and parameter:device() == device)
end

local state = model:state_dict()
local copy = nn.Sequential(
    nn.Flatten(),
    nn.Linear(16, 8, { seed = 3, device = device }),
    nn.ReLU(),
    nn.Linear(8, 2, { seed = 4, device = device })
)
copy:load_state_dict(state)
model:eval()
copy:eval()
assert((model(input) - copy(input)):abs():max():get() == 0)
model:train()
assert(model.layers[2]:training_mode() == true and model.layers[4]:training_mode() == true)
model:eval()
assert(model.layers[2]:training_mode() == false)

local from_table = nn.Sequential({ nn.Linear(2, 2, { seed = 5, device = device }), nn.Tanh(),
    nn.Linear(2, 1, { seed = 6, device = device }) })
local scalar_input = sm.randn({ 1, 2 }, sm.random.generator(2), { device = device })
assert(from_table(scalar_input):shape()[2] == 1)
local nested = nn.Sequential(nn.Sequential(nn.Linear(2, 2, { seed = 7, device = device }), nn.ReLU()),
    nn.Linear(2, 1, { seed = 8, device = device }))
assert(#nested:parameters() == 4)
local empty = nn.Sequential()
assert(empty(scalar_input) == scalar_input)
local identity = nn.Identity()
assert(identity(scalar_input) == scalar_input)

local rank4 = sm.randn({ 2, 3, 2, 2 }, sm.random.generator(3), { device = device })
assert(nn.Flatten()(rank4):shape()[1] == 2 and nn.Flatten()(rank4):shape()[2] == 12)
assert(nn.Flatten(1)(rank4):shape()[1] == 24)
assert(nn.Flatten(2, 2)(rank4):shape()[1] == 2 and nn.Flatten(2, 2)(rank4):shape()[2] == 3)
assert(nn.Flatten()(sm.randn({ 4 }, sm.random.generator(4), { device = device })):shape()[1] == 4)
check.gradient(function(t) return nn.Flatten()(t):sum() end, { rank4:clone() })

local compiled = sm.jit(copy)
assert((compiled(input) - copy(input)):abs():max():get() < 1e-6)
check.fails("module arguments", function() nn.Sequential(nn.Linear(2, 2), 3) end)
check.fails("dense array of modules", function() nn.Sequential({ [1] = nn.ReLU(), [3] = nn.ReLU() }) end)
check.fails("integer", function() nn.Flatten(1.5) end)
print("PASS " .. device .. " Sequential, Flatten, and Identity")
