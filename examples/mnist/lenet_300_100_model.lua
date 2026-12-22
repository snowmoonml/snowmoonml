-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local random = require("snowmoon.core.random")

local function forward(self, images)
    local normalized = (images - 0.1307) / 0.3081
    return self.classifier(self.relu(self.hidden2(self.relu(self.hidden1(normalized)))))
end

return function(seed, device)
    local draw = random(seed)
    local function linear(inputs, outputs)
        local layer = sm.nn.Linear(inputs, outputs, seed, device)
        local weights, biases = {}, {}
        local scale = math.sqrt(2 / inputs)
        for index = 1, inputs * outputs, 2 do
            local magnitude, angle = scale * math.sqrt(-2 * math.log(draw())), 2 * math.pi * draw()
            weights[index] = magnitude * math.cos(angle)
            if index < inputs * outputs then weights[index + 1] = magnitude * math.sin(angle) end
        end
        for index = 1, outputs do biases[index] = (2 * draw() - 1) / math.sqrt(inputs) end
        sm.no_grad(function()
            layer.weight:copy_(sm.tensor(weights, { outputs, inputs }, { device = device }))
            layer.bias:copy_(sm.tensor(biases, nil, { device = device }))
        end)
        return layer
    end

    local hidden1, hidden2, classifier = linear(784, 300), linear(300, 100), linear(100, 10)
    local model = sm.nn.Module(forward, nil, { hidden1, hidden2, classifier })
    model.hidden1, model.hidden2, model.classifier, model.relu = hidden1, hidden2, classifier, sm.nn.ReLU()
    return model
end
