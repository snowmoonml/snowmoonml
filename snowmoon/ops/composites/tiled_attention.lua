-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cuda = require("snowmoon.backend.cuda.tiled_attention")
local layout = require("snowmoon.core.layout")
local tensor = require("snowmoon.core.tensor")
local dropout_plan = require("snowmoon.ops.dropout_plan")
local registry = require("snowmoon.ops.registry")

local tiled = { supported = cuda.supported }

registry.define{
    name = "tiled_attention", arity = 3, parameters = 5, internal = true,
    save_inputs = { 1, 2, 3 }, save_output = true,
    shape = function(inputs, scale, probability, seed, normalize, row_sum)
        local shape = inputs[1].shape
        assert(#shape == 4 and shape[4] == 64 and inputs[1].count > 0, "tiled attention expects nonempty [batch, heads, time, 64]")
        for i = 2, 3 do assert(layout.same_shape(shape, inputs[i].shape), "Q, K and V must have the same shape") end
        local heads, time = shape[2], shape[3]
        local groups, padded = shape[1] * heads, math.ceil(time / 16) * 16
        assert(groups * padded <= 65535 * 4, "tiled attention exceeds its grid size")
        return { shape = shape, heads = heads, time = time, groups = groups, padded = padded, scale = scale,
            normalize = normalize, row_sum = row_sum,
            dropout = dropout_plan.seeded(shape, probability or 0, probability == nil and 0 or seed) }
    end,
    forward = { cuda = cuda.forward },
    backward = function(gradient, node, output)
        local results, states = {}, {}
        for i = 1, 3 do
            results[i] = tensor.empty(node.plan.shape, "cuda", "float32")
            states[i] = tensor.state(results[i])
        end
        cuda.backward(states, node.plan, tensor.state(gradient), tensor.state(output))
        return unpack(results)
    end,
}

function tiled.call(query, key, value, divisor, probability, seed, normalize, row_sum)
    return registry.call("tiled_attention", query, key, value, 1 / divisor, probability, seed, normalize, row_sum)
end

return tiled
