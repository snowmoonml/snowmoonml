-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local nn = sm.nn
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }
local x = sm.tensor({ -2, -0.5, 0, 0.5, 2 }, nil, options)
local smooth = sm.tensor({ -2, -0.5, 0.5, 2 }, nil, options)
local leaky_slope = 0.1
local alpha = 1.6732632423543772
local scale = 1.0507009873554805

check.tensor(nn.relu(x):to("cpu"), { 5 }, { 0, 0, 0, 0.5, 2 })
check.tensor(x:relu():to("cpu"), { 5 }, { 0, 0, 0, 0.5, 2 })
check.tensor(nn.leaky_relu(x, leaky_slope):to("cpu"), { 5 },
    { -2 * leaky_slope, -0.5 * leaky_slope, 0, 0.5, 2 }, 1e-6)
check.tensor(x:leaky_relu():to("cpu"), { 5 }, { -0.02, -0.005, 0, 0.5, 2 }, 1e-7)
check.tensor(nn.elu(x):to("cpu"), { 5 },
    { math.exp(-2) - 1, math.exp(-0.5) - 1, 0, 0.5, 2 }, 1e-6)
check.tensor(nn.selu(x):to("cpu"), { 5 }, {
    scale * alpha * (math.exp(-2) - 1), scale * alpha * (math.exp(-0.5) - 1),
    0, scale * 0.5, scale * 2,
}, 1e-5)
check.tensor(nn.sigmoid(x):to("cpu"), { 5 }, {
    1 / (1 + math.exp(2)), 1 / (1 + math.exp(0.5)), 0.5,
    1 / (1 + math.exp(-0.5)), 1 / (1 + math.exp(-2)),
}, 1e-6)
check.tensor(nn.tanh(x):to("cpu"), { 5 }, {
    math.tanh(-2), math.tanh(-0.5), 0, math.tanh(0.5), math.tanh(2),
}, 1e-6)

local modules = {
    { "ReLU", nn.ReLU(), nn.relu(x) },
    { "LeakyReLU", nn.LeakyReLU(leaky_slope), nn.leaky_relu(x, leaky_slope) },
    { "ELU", nn.ELU(0.5), nn.elu(x, 0.5) },
    { "SELU", nn.SELU(), nn.selu(x) },
    { "Sigmoid", nn.Sigmoid(), nn.sigmoid(x) },
    { "Tanh", nn.Tanh(), nn.tanh(x) },
}
for _, entry in ipairs(modules) do
    local output = entry[2](x:detach())
    assert(output:shape()[1] == 5, entry[1])
    assert((output - entry[3]:detach()):abs():max():get() < 1e-6, entry[1])
end
assert((nn.GELU()(x) - nn.gelu(x)):abs():max():get() == 0)
assert((nn.GELU("none")(x) - nn.gelu(x, "none")):abs():max():get() == 0)
assert((nn.SiLU()(x) - nn.silu(x)):abs():max():get() == 0)
local logits = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, options)
assert((nn.Softmax()(logits) - nn.softmax(logits)):abs():max():get() < 1e-6)
assert((nn.Softmax(1)(logits) - nn.softmax(logits, 1)):abs():max():get() < 1e-6)
assert((nn.LogSoftmax()(logits) - nn.log_softmax(logits)):abs():max():get() < 1e-6)
assert((nn.Identity()(x) - x):abs():max():get() == 0)
assert(sm.tensor({ 1, 2 }):relu():get(1) == 1)

for _, fn in ipairs({
    function(t) return nn.relu(t):sum() end,
    function(t) return nn.leaky_relu(t, 0.2):sum() end,
    function(t) return nn.elu(t):sum() end,
    function(t) return nn.selu(t):sum() end,
}) do
    check.gradient(fn, { smooth:clone() })
end
for _, factory in ipairs({
    function() return nn.ReLU() end,
    function() return nn.LeakyReLU(0.2) end,
    function() return nn.ELU(0.5) end,
    function() return nn.SELU() end,
    function() return nn.GELU() end,
    function() return nn.SiLU() end,
    function() return nn.Sigmoid() end,
    function() return nn.Tanh() end,
}) do
    local layer = factory()
    check.gradient(function(t) return layer(t):sum() end, { smooth:clone() })
end

local compiled = sm.jit(function(t) return nn.relu(t) + nn.leaky_relu(t, 0.1) end)
check.tensor(compiled(sm.tensor({ -2, 2 }, nil, options)):to("cpu"), { 2 }, { -0.2, 4 }, 1e-6)
check.fails("finite number", function() nn.LeakyReLU(math.huge) end)
check.fails("finite number", function() nn.ELU(0 / 0) end)
check.fails("approximate", function() nn.GELU("bad") end)
check.fails("Softmax axis", function() nn.Softmax(0) end)
print("PASS " .. device .. " activation functions and modules")
