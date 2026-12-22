-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local nn = require("snowmoon").nn

local function forward(self, images)
    return self.classifier(self.relu(self.hidden(images)))
end

return function(features, hidden_size, classes, device)
    local hidden = nn.Linear(features, hidden_size, 1729, device)
    local relu = nn.ReLU()
    local classifier = nn.Linear(hidden_size, classes, 1730, device)
    local model = nn.Module(forward, nil, { hidden, relu, classifier })
    model.hidden, model.relu, model.classifier = hidden, relu, classifier
    return model
end
