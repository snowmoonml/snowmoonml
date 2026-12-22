-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cuda = require("snowmoon.backend.cuda.depthwise2d")
local gradients = require("snowmoon.ops.gradients")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local depthwise = {}

function depthwise.eligible(input, weight)
    local x, w = tensor.state(input), tensor.state(weight)
    return x.buffer.device == "cuda" and w.buffer.device == "cuda" and x.buffer.dtype == "float32"
        and w.buffer.dtype == "float32" and layout.is_contiguous(x) and layout.is_contiguous(w)
        and layout.same_shape(w.shape, { x.shape[4], 3, 3, 1 })
end

registry.define{
    name = "depthwise2d", arity = 2, internal = true,
    shape = function(inputs) return { shape = inputs[1].shape } end,
    forward = { cuda = cuda.forward }, save_inputs = gradients.save_other,
    backward = function(g, node)
        local input, weight = unpack(node.arguments)
        local gradient, shape = tensor.state(g), node.plan.shape
        local dx, dw
        if node.parents[1] then
            dx = tensor.empty(shape, "cuda", "float32")
            cuda.input_gradient(tensor.state(dx), tensor.state(weight), gradient, shape)
        end
        if node.parents[2] then
            dw = tensor.empty(weight:shape(), "cuda", "float32")
            cuda.weight_gradient(tensor.state(dw), tensor.state(input), gradient, shape)
        end
        return dx, dw
    end,
}

return depthwise
