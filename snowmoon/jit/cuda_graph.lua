-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local native = require("snowmoon.backend.cuda.graph")
local capture = require("snowmoon.core.capture")
local compiler = require("snowmoon.backend.cuda.compiler")
local execute = require("snowmoon.jit.execute")
local fusion = require("snowmoon.jit.fusion")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local streams = require("snowmoon.backend.cuda.stream")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")
local trace = require("snowmoon.jit.trace")

local methods = {}
local states = setmetatable({}, { __mode = "k" })

-- These kernels and views can be planned using metadata alone. Pointwise
-- kernels are admitted by their registry definition.
local supported = {
    cast = true, detach = true, reshape = true, transpose = true, permute = true,
    expand = true, slice = true, select = true, stack_axis = true,
    sum = true, mean = true, max = true, min = true, argmax = true, argmin = true,
    softmax = true, quantized_linear = true, pool2d = true, pool3d = true, adaptive_pool3d = true,
    unfold3d = true, fold3d = true,
}

local function validate(value, expected, label)
    local state = tensor.state(value)
    assert(state and not state.buffer.symbolic and state.buffer.device == "cuda", label .. " must be a CUDA tensor")
    if expected then
        assert(state.buffer.dtype == expected.buffer.dtype and layout.same_shape(state.shape, expected.shape),
            label .. " shape or dtype does not match the capture")
    end
    assert(not tape.tracks(value), label .. " tracks gradients; use sm.no_grad for inference")
    return state
end

local function launch(state, outputs, inputs)
    for index, value in ipairs(state.inputs) do value:copy_(inputs[index]) end
    native.launch(state.handle)
    if outputs then
        for index, value in ipairs(outputs) do value:copy_(state.outputs[index]) end
    else
        outputs = {}
        for index, value in ipairs(state.outputs) do outputs[index] = value:clone() end
    end
    return unpack(outputs)
end

local function execute_graph(state, outputs, inputs, count)
    assert(streams.current() == state.stream, "CUDA graph must replay on its capture owner stream")
    assert(count == #state.inputs, "CUDA graph input count does not match the capture")
    for index = 1, count do
        validate(inputs[index], tensor.state(state.inputs[index]), "CUDA graph input " .. index)
    end
    if outputs then
        assert(layout.dense_length(outputs, "CUDA graph outputs", tensor.state) == #state.outputs,
            "CUDA graph output count does not match the capture")
        local seen = {}
        for index, value in ipairs(outputs) do
            local destination = validate(value, tensor.state(state.outputs[index]), "CUDA graph output " .. index)
            tensor.assert_writable(destination)
            tape.assert_writes_allowed(value)
            assert(not seen[destination.buffer], "CUDA graph output destinations cannot share storage")
            seen[destination.buffer] = true
        end
    end

    return tape.no_grad(launch, state, outputs, inputs)
end

local function current(graph)
    capture.require_eager("using a CUDA graph")
    replay.reject("using a CUDA graph")
    assert(not registry.forward_active(), "CUDA graph replay is for inference")
    return assert(states[graph], "CUDA graph is closed")
end

function methods:replay(...)
    return execute_graph(current(self), nil, { ... }, select("#", ...))
end

function methods:replay_into(outputs, ...)
    assert(type(outputs) == "table", "expected an array of CUDA graph output destinations")
    return execute_graph(current(self), outputs, { ... }, select("#", ...))
end

function methods:node_count()
    return current(self).count
end

function methods:close()
    capture.require_eager("closing a CUDA graph")
    replay.reject("closing a CUDA graph")
    local state = states[self]
    if not state then return end
    local failure = native.destroy(state.handle, state.stream)
    states[self] = nil
    if failure then error(failure, 2) end
end

local function prepare(fn, examples)
    local inputs, values = {}, {}
    for index, value in ipairs(examples) do
        local source = validate(value, nil, "CUDA graph example " .. index)
        local input = tensor.empty(source.shape, "cuda", source.buffer.dtype)
        inputs[index], values[index] = input, input
    end

    local program = trace(fn, inputs, true, "sm.cuda.graph")
    for index, value in ipairs(program.constants) do
        validate(value, nil, "CUDA graph constant " .. index)
        values[-index] = value
    end
    for _, node in ipairs(program.nodes) do
        assert(node.device == "cuda" and not node.extension and (registry.pointwise(node.name) or supported[node.name]),
            "CUDA graph does not support operator " .. node.name)
    end
    program.regions = fusion(program)

    local commands, outputs = {}, nil
    compiler.capture_launches(function(handle, name, blocks, threads, parameters, args, owners)
        commands[#commands + 1] = { handle = handle, name = name, blocks = blocks, threads = threads,
            parameters = parameters, args = args, owners = owners }
    end, function()
        outputs = { execute(program, values) }
    end)
    local owner_stream = streams.current()
    local handle, count = native.instantiate(commands, values, owner_stream)
    return { handle = handle, count = count, inputs = inputs, outputs = outputs, stream = owner_stream }
end

return function(fn, examples)
    capture.require_eager("capturing a CUDA graph")
    replay.reject("capturing a CUDA graph")
    assert(type(fn) == "function", "sm.cuda.graph expects an inference function")
    assert(not registry.forward_active(), "CUDA graph capture is for inference")
    assert(precision.get("autocast") == "float32" and precision.get("matmul") == "float32",
        "CUDA graph capture requires the default precision scopes")
    assert(layout.dense_length(examples, "CUDA graph examples", tensor.state) > 0,
        "CUDA graph requires at least one example input")
    for index, value in ipairs(examples) do validate(value, nil, "CUDA graph example " .. index) end
    local state = tape.no_grad(prepare, fn, examples)
    local result = setmetatable({}, { __index = methods })
    states[result] = state
    return result
end
