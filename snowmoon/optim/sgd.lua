-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local optimizer = require("snowmoon.optim.optimizer")

local function update(_, gradient, _, settings)
    return settings.lr * gradient
end

return function(parameters, options)
    return optimizer.new(parameters, "SGD", optimizer.options({ lr = 0.01 }, options), update)
end
