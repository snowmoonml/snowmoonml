-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")

-- Exercise native LuaJIT tracing without running a large model.
jit.opt.start("hotloop=12", "hotexit=2")
local nn, tensor = sm.nn, sm.tensor
local function forward(self, input) return input + self.weight end
local function module()
    local weight = tensor({ 2 }):requires_grad_()
    local layer = nn.Module(forward, { weight })
    layer.weight = weight
    return layer
end

local matrix = tensor({ 1, -2, 3, 4 }, { 2, 2 })
local sequence = matrix:reshape({ 1, 2, 2 })
local image = matrix:reshape({ 1, 2, 2, 1 })
local volume = matrix:reshape({ 1, 1, 2, 2, 1 })
local modules = {
    { "Module", module, matrix },
    { "Linear", function() return nn.Linear(2, 2, 17) end, matrix },
    { "Linear with LoRA", function() return nn.lora.attach(nn.Linear(2, 2, 17), { rank = 1, seed = 17 }) end, matrix },
    { "Dropout", function() return nn.Dropout(0.25, { seed = 17 }) end, matrix },
    { "LSTM", function() return nn.LSTM(2, 2, { seed = 17 }) end, sequence },
    { "GRU", function() return nn.GRU(2, 2, { seed = 17 }) end, sequence },
    { "LSTMCell", function() return nn.LSTMCell(2, 2, { seed = 17 }) end, matrix },
    { "GRUCell", function() return nn.GRUCell(2, 2, { seed = 17 }) end, matrix },
    { "Conv1d", function() return nn.Conv1d(2, 2, 2, { seed = 17 }) end, sequence },
    { "Conv2d", function() return nn.Conv2d(1, 2, 2, { seed = 17 }) end, image },
    { "Conv3d", function() return nn.Conv3d(1, 2, { 1, 2, 2 }, { seed = 17 }) end, volume },
    { "MaxPool2d", function() return nn.MaxPool2d(2) end, image },
    { "AvgPool2d", function() return nn.AvgPool2d(2) end, image },
    { "MaxPool3d", function() return nn.MaxPool3d({ 1, 2, 2 }) end, volume },
    { "AvgPool3d", function() return nn.AvgPool3d({ 1, 2, 2 }) end, volume },
    { "AdaptiveMaxPool2d", function() return nn.AdaptiveMaxPool2d(1) end, image },
    { "AdaptiveAvgPool2d", function() return nn.AdaptiveAvgPool2d(1) end, image },
    { "AdaptiveMaxPool3d", function() return nn.AdaptiveMaxPool3d(1) end, volume },
    { "AdaptiveAvgPool3d", function() return nn.AdaptiveAvgPool3d(1) end, volume },
    { "Embedding", function() return nn.Embedding(3, 2, 17) end, sm.indices({ 1, 2, 3 }) },
    { "LayerNorm", function() return nn.LayerNorm(2) end, matrix },
    { "Attention", function() return nn.Attention(2, { context = 2, heads = 1, seed = 17 }) end, sequence },
    { "ReLU", nn.ReLU, matrix },
}

local function run(factory, input, make_optimizer, tracked)
    local layer = factory()
    local parameters = layer:parameters()
    local optimizer = make_optimizer and make_optimizer(parameters)
    tracked[layer] = "module"
    if optimizer then tracked[optimizer] = "optimizer" end
    for _, value in ipairs(parameters) do tracked[value] = "parameter" end
    for _ = 1, 48 do
        local loss = layer(input):sum()
        local value = loss:get()
        assert(value == value and math.abs(value) < math.huge)
        if optimizer then
            loss:backward()
            optimizer:step()
            optimizer:zero_grad()
        end
    end
end

local function verify(name, factory, input, make_optimizer)
    local tracked = setmetatable({}, { __mode = "k" })
    for iteration = 1, 8 do
        sm.memory.scope(run, factory, input, make_optimizer, tracked)
        local _, survivor = next(tracked)
        assert(not survivor, ("%s retained a %s after iteration %d"):format(name, tostring(survivor), iteration))
    end
end

for _, row in ipairs(modules) do
    local name, factory, input = unpack(row)
    assert(factory().forward == factory().forward, name .. " needs a shared forward function")
    verify(name, factory, input)
end
for _, name in ipairs({ "SGD", "AdamW" }) do
    verify(name, module, matrix, sm.optim[name])
end
print(("PASS LuaJIT lifetime and shared forwards for %d module constructors and both optimizers"):format(#modules))
