-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local resize2d = require("snowmoon.nn.resize2d")
local spatial = require("snowmoon.nn.spatial")

local upsample = {}

function upsample.Upsample(size, options)
    assert(type(size) == "table", "Upsample size must be a {height, width} pair")
    local height, width = spatial.pair(size, 1, "Upsample size")
    if options == nil then options = {} end
    assert(type(options) == "table", "Upsample options must be a table")
    for key in pairs(options) do
        assert(key == "mode" or key == "align_corners", "unknown Upsample option: " .. tostring(key))
    end
    local mode = options.mode == nil and "bilinear" or options.mode
    assert(mode == "bilinear" or mode == "nearest", "Upsample mode must be 'bilinear' or 'nearest'")
    assert(options.align_corners == nil or (mode == "bilinear" and type(options.align_corners) == "boolean"),
        "Upsample align_corners is a boolean option for bilinear mode")
    local settings = {}
    for key, value in pairs(options) do settings[key] = value end
    local layer = Module(function(_, input)
        return resize2d(input, { height, width }, settings)
    end)
    layer.size = { height, width }
    layer.options = settings
    return layer
end

return upsample
