-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.boolean")
local cuda = require("snowmoon.backend.cuda.boolean")
local reduction = require("snowmoon.ops.reduction")
local registry = require("snowmoon.ops.registry")

for _, name in ipairs({ "isfinite", "isnan", "isinf" }) do
    registry.define{
        name = name, arity = 1, boolean = true, integer = true, bfloat16 = true, float16 = true, float64 = true,
        shape = function(inputs) return { shape = inputs[1].shape, dtype = "bool" } end,
        forward = { cpu = cpu.predicate(name), cuda = cuda.predicate(name) },
    }
end

for _, name in ipairs({ "all", "any" }) do
    local all = name == "all"
    registry.define{
        name = name, arity = 1, parameters = 2, boolean = true, integer = true, bfloat16 = true, float16 = true, float64 = true,
        shape = function(inputs, axis, keepdim)
            local plan = reduction(inputs[1], axis, keepdim)
            plan.dtype = "bool"
            return plan
        end,
        forward = { cpu = cpu.reduce(all), cuda = cuda.reduce(all) },
    }
end
