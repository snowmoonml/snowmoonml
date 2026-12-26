-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")

return function(bands, classes, device)
    local function layer(input, output, width, stride, seed)
        return sm.nn.Conv1d(input, output, width, {
            stride = stride, padding = math.floor(width / 2), seed = seed, device = device,
        })
    end
    local stem = layer(bands, 24, 5, 2, 89)
    local first = layer(24, 32, 5, 2, 97)
    local second = layer(32, 48, 5, 2, 101)
    local residual = layer(48, 48, 3, 1, 103)
    local classifier = sm.nn.Linear(48, classes, 107, device)
    local relu = sm.nn.ReLU()

    local network = sm.nn.Module(function(_, input)
        local features = relu(stem(input))
        features = relu(first(features))
        features = relu(second(features))
        features = relu(residual(features) + features)
        return classifier(features:mean(2) + features:max(2))
    end, nil, { stem, first, second, residual, classifier })
    network:register_buffer("completed_updates", sm.full({}, 0, { device = device, dtype = "int64" }))
    return network
end
