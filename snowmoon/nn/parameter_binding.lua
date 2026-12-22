-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local device = require("snowmoon.core.device")
local layout = require("snowmoon.core.layout")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local binding = {}

function binding.options(options, fields, layer)
    assert(type(options) == "table", layer .. " options must be a table")
    for name in pairs(options) do
        assert(fields[name], "unknown " .. layer .. " option: " .. tostring(name))
    end
end

function binding.device(requested, weight, bias)
    if requested == nil then
        local source = tensor.state(weight) or tensor.state(bias)
        if source then return source.buffer.device end
    end
    return device.normalize(requested)
end

function binding.tensor(value, shape, target, format, name)
    capture.require_eager("binding a layer parameter")
    local state = tensor.state(value)
    assert(state and not tape.node(tape.graph(), value), name .. " must be a leaf tensor")
    assert(layout.same_shape(shape, state.shape), name .. " shape mismatch")
    assert(state.buffer.device == target and state.buffer.dtype == format, name .. " device or dtype mismatch")
    return value
end

return binding
