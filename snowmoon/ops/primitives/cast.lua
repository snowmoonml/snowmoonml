-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.cast")
local cuda = require("snowmoon.backend.cuda.cast")
local dtype = require("snowmoon.core.dtype")
local registry = require("snowmoon.ops.registry")

registry.define{
    name = "cast", arity = 1, parameters = 1, bfloat16 = true, float16 = true, float64 = true, boolean = true, integer = true, higher_order = true,
    shape = function(inputs, target)
        assert(target ~= nil, "cast requires a dtype")
        local source = inputs[1].buffer.dtype
        local destination = dtype.resolve(target).name
        assert(source == destination or source == "bool" or destination == "bool"
            or (dtype.is_integer(source) and (dtype.is_integer(destination) or dtype.is_floating(destination)))
            or (dtype.is_floating(source) and (dtype.is_floating(destination) or dtype.is_integer(destination))),
            "cast supports numeric, integer, and bool conversions")
        return { shape = inputs[1].shape, dtype = destination,
            stop_gradient = destination == "bool" or dtype.is_integer(destination) }
    end,
    forward = { cpu = cpu, cuda = cuda.forward },
    jvp = function(d, output)
        assert(not dtype.is_narrow_float(output:dtype()),
            "jvp does not support casting a tangent-bearing tensor to " .. output:dtype())
        return d[1]:cast(output:dtype())
    end,
    -- The engine converts the straight-through gradient to the source gradient dtype.
    backward = function(g) return g end,
}
