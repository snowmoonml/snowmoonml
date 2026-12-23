-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local nn = sm.nn
local check = require("tests.check")

local device = arg[1] or "cpu"
local layer1 = nn.Linear(2, 3, { seed = 1, device = device })
local layer2 = nn.Linear(3, 2, { seed = 2, device = device })
local list = nn.ModuleList(layer1, nn.ReLU(), layer2)
assert(#list == 3 and list[1] == layer1 and list[3] == layer2)
local count = 0
for index, layer in ipairs(list) do
    count = count + 1
    assert(index <= 3 and layer == list[index])
end
assert(count == 3)
assert(#list:parameters() == 4)
local model = nn.Module(function(self, input)
    local output = input
    for index = 1, #self.layers do output = self.layers[index](output) end
    return output
end)
assert(model:add_module("layers", list) == model)
local x = sm.randn({ 2, 2 }, sm.random.generator(3), { device = device })
local y = model(x)
assert(y:shape()[1] == 2 and y:shape()[2] == 2)
local state = model:state_dict()
assert(state["layers.1.weight"] ~= nil and state["layers.3.bias"] ~= nil)
local copy = nn.ModuleList(nn.Linear(2, 3, { seed = 4, device = device }), nn.ReLU(),
    nn.Linear(3, 2, { seed = 5, device = device }))
local other = nn.Module(function(self, input)
    local output = input
    for index = 1, #self.layers do output = self.layers[index](output) end
    return output
end):register_module("layers", copy)
other:load_state_dict(state)
assert((model(x) - other(x)):abs():max():get() == 0)

local applied = 0
model:apply(function(module)
    applied = applied + 1
    assert(module ~= nil)
end)
assert(applied >= 5)
model:train()
assert(list[1]:training_mode() == true)
model:eval()
assert(list[1]:training_mode() == false)
model:zero_grad()
for _, parameter in ipairs(model:parameters()) do assert(parameter.grad == nil) end

assert(model:to("cpu") == model)
assert((model(x) - y):abs():max():get() == 0)
check.fails("expected device", function() model:to("tpu") end)
local compiled = sm.jit(model)
assert((compiled(x) - model(x)):abs():max():get() < 1e-6)
local function table_list()
    local layers = nn.ModuleList({ nn.ReLU(), nn.Tanh() })
    assert(#layers == 2 and layers[2] == layers[2])
    return layers
end
table_list()
local empty = nn.ModuleList()
assert(#empty == 0 and #empty:parameters() == 0)
check.fails("not callable", function() list(x) end)
check.fails("module arguments", function() nn.ModuleList(nn.ReLU(), 3) end)
check.fails("dense array of modules", function() nn.ModuleList({ [1] = nn.ReLU(), [3] = nn.ReLU() }) end)
print("PASS " .. device .. " ModuleList, apply, add_module, zero_grad, and numeric indexing")
