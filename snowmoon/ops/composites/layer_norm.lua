-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cuda = require("snowmoon.backend.cuda.layer_norm")
local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function define_rows(name, recompute)
    registry.define{
        name = name, arity = 1, parameters = 1, internal = true,
        shape = function(inputs, epsilon)
            local shape = inputs[1].shape
            return { shape = shape, width = shape[#shape], epsilon = epsilon, recompute = recompute }
        end,
        forward = { cuda = cuda.forward },
        save_inputs = recompute and { 1 } or nil,
        backward = function(gradient, node)
            local result = tensor.empty(node.plan.shape, "cuda", "float32")
            local original = recompute and tensor.state(node.arguments[1]) or nil
            cuda.backward(tensor.state(result), node.plan, tensor.state(gradient), original)
            return result
        end,
    }
end

define_rows("layer_norm_rows", false)
define_rows("layer_norm_recompute_rows", true)

return function(input, axis, width, epsilon, single_use, select_replay)
    local state = tensor.state(input)
    if state.buffer.device == "cuda" and state.buffer.dtype == "float32"
        and axis > 0 and axis <= 2 and state.count > 0 and width <= cuda.max_width
        and not capture.current() and not registry.higher_order() and layout.is_contiguous(state) then
        local recompute = width > 128 and (single_use or (select_replay and select_replay("layer_norm", state.count * 4)))
        local operation = recompute and "layer_norm_recompute_rows" or "layer_norm_rows"
        return registry.call(operation, input, epsilon)
    end
    local centered = input - input:sum(axis, true) / width
    local variance = (centered * centered):sum(axis, true) / width
    return centered / (variance + epsilon):sqrt()
end
