-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local backward = require("snowmoon.autograd.backward")
local capture = require("snowmoon.core.capture")
local cuda = require("snowmoon.backend.cuda.gelu")
local layout = require("snowmoon.core.layout")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local replay = {}

local function forward(fn, layer, activate, input)
    return fn(layer, activate(input))
end

local function cpu_activation(activate, input, needs_gradient)
    if not needs_gradient then return activate(input) end
    local state = tensor.state(input)
    local leaf = tensor.alias(state, state.shape, state.strides, state.offset, state.count)
    local graph = { single_use = true }
    local output = tape.scope(graph, true, function()
        tape.require_grad(leaf, true)
        return activate(leaf)
    end)
    return output, graph, leaf
end

local function gradients(gradient, node)
    local input, weight = unpack(node.arguments)
    local plan = node.plan
    local activation_gradient, input_gradient, weight_gradient
    if node.parents[1] then activation_gradient = gradient:matmul(weight) end

    if plan.use_cuda then
        if node.parents[2] then
            weight_gradient = plan.activate(input):transpose(1, 2):matmul(gradient):transpose(1, 2)
        end
        if activation_gradient then
            local state, seed = tensor.state(input), tensor.state(activation_gradient)
            input_gradient = tensor.empty(state.shape, "cuda", "float32")
            cuda.backward(tensor.state(input_gradient), state, seed)
        end
    else
        local activation, graph, leaf = cpu_activation(plan.activate, input, activation_gradient ~= nil)
        if node.parents[2] then
            weight_gradient = activation:transpose(1, 2):matmul(gradient):transpose(1, 2)
        end
        if graph then
            input_gradient = tape.scope(graph, false, backward.run, graph, activation, activation_gradient)[leaf]
        end
    end
    return input_gradient, weight_gradient
end

local definition = { name = "gelu_projection_replay", arity = 2, save_inputs = { 1, 2 }, backward = gradients }
local function identity(value) return value end

function replay.install(model, observe)
    -- All feed-forward blocks in this model run on the same CUDA stream.
    -- The matmul consumes this scratch before another block can overwrite it.
    local workspace
    local function cuda_activation(input)
        local state = tensor.state(input)
        if not workspace or not layout.same_shape(tensor.state(workspace).shape, state.shape) then
            workspace = tensor.empty(state.shape, "cuda", "float32")
        end
        cuda.forward(tensor.state(workspace), nil, { state })
        return workspace
    end

    for _, block in ipairs(model.blocks) do
        local project, original = block.contract.forward, block.activate
        local function cpu_forward_activation(input)
            local value = original(input)
            if observe then observe(value) end
            return value
        end
        local cpu_plan = { activate = original }
        local cuda_plan = { use_cuda = true, activate = cuda_activation }
        block.activate = identity
        block.contract.forward = function(layer, input)
            local state = tensor.state(input)
            local use_cuda = state and state.buffer.device == "cuda"
            if capture.current() or not tape.recording() or not state or state.buffer.dtype ~= "float32"
                or #state.shape ~= 2 or state.count == 0 or layer.bias
                or (use_cuda and (not tape.graph().single_use or not layout.is_contiguous(state))) then
                return forward(project, layer, original, input)
            end
            local activate = use_cuda and cuda_activation or cpu_forward_activation
            local result = tape.no_grad(forward, project, layer, activate, input)
            tape.record(definition, result, use_cuda and cuda_plan or cpu_plan, input, layer.weight)
            return result
        end
    end
end

return replay
