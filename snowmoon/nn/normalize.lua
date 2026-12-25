-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local functional = require("snowmoon.nn.functional")
local tensor = require("snowmoon.core.tensor")

local normalize = {}

normalize.normalize = functional.normalize

function normalize.normalize_(input, options)
    assert(tensor.state(input), "normalize_ expects a tensor")
    local result = functional.normalize(input, options)
    return input:copy_(result)
end

function normalize.Normalize(options)
    local settings = options
    if settings == nil then settings = {} end
    assert(type(settings) == "table", "Normalize options must be a table")
    local copy = {}
    for key, value in pairs(settings) do copy[key] = value end
    local layer = Module(function(_, input) return functional.normalize(input, copy) end)
    layer.options = copy
    return layer
end

return normalize
