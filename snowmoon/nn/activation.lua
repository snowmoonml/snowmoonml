-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local op = require("snowmoon.ops.registry").call
local Module = require("snowmoon.nn.module")

local function relu(input)
    return op("where", op("le", input, 0), 0, input)
end

local function forward(_, input)
    return relu(input)
end

return {
    relu = relu,
    ReLU = function() return Module(forward) end,
}
