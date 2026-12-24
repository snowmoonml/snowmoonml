-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")
local activations = require("snowmoon.ops.composites.activations")
local gelu = require("snowmoon.ops.composites.gelu")
local silu = require("snowmoon.ops.primitives.silu")
local softmax = require("snowmoon.ops.composites.softmax")

local function finite(value, name)
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
        name .. " must be a finite number")
    return value
end

local function relu_forward(_, input)
    return activations.relu(input)
end

local function leaky_relu_forward(self, input)
    return activations.leaky_relu(input, self.negative_slope)
end

local function elu_forward(self, input)
    return activations.elu(input, self.alpha)
end

local function selu_forward(_, input)
    return activations.selu(input)
end

local function gelu_forward(self, input)
    return gelu(input, self.approximate)
end

local function silu_forward(_, input)
    return silu(input)
end

local function sigmoid_forward(_, input)
    return activations.sigmoid(input)
end

local function tanh_forward(_, input)
    return activations.tanh(input)
end

local function softmax_forward(self, input)
    return softmax.softmax(input, self.axis)
end

local function log_softmax_forward(self, input)
    return softmax.log_softmax(input, self.axis)
end

local function axis_option(axis)
    if axis == nil then return nil end
    assert(type(axis) == "number" and axis >= 1 and axis < 2^53 and axis % 1 == 0,
        "Softmax axis must be a positive integer")
    return axis
end

local activation = {
    relu = activations.relu,
    leaky_relu = activations.leaky_relu,
    elu = activations.elu,
    selu = activations.selu,
    sigmoid = activations.sigmoid,
    tanh = activations.tanh,
}

function activation.swiglu(gate, up)
    local gate_state, up_state = tensor.state(gate), tensor.state(up)
    local native = gate_state and up_state and gate_state.buffer.device == "cuda"
        and gate_state.buffer.dtype == up_state.buffer.dtype
        and (gate_state.buffer.dtype == "float32"
            or (gate_state.buffer.dtype == "bfloat16" and precision.get("activations") == "bfloat16"))
    if native and gate_state.buffer.device == up_state.buffer.device
        and layout.same_shape(gate_state.shape, up_state.shape)
        and layout.is_contiguous(gate_state) and layout.is_contiguous(up_state)
        and gate_state.count > 0 and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() then
        return registry.call("swiglu", gate, up)
    end
    return silu(gate) * up
end

function activation.ReLU()
    return Module(relu_forward)
end

function activation.LeakyReLU(negative_slope)
    local slope = negative_slope == nil and 0.01 or finite(negative_slope, "LeakyReLU negative_slope")
    local layer = Module(leaky_relu_forward)
    layer.negative_slope = slope
    return layer
end

function activation.ELU(alpha)
    alpha = alpha == nil and 1 or finite(alpha, "ELU alpha")
    local layer = Module(elu_forward)
    layer.alpha = alpha
    return layer
end

function activation.SELU()
    return Module(selu_forward)
end

function activation.GELU(approximate)
    if approximate == nil then approximate = "tanh" end
    assert(approximate == "tanh" or approximate == "none", "GELU approximate must be 'tanh' or 'none'")
    local layer = Module(gelu_forward)
    layer.approximate = approximate
    return layer
end

function activation.SiLU()
    return Module(silu_forward)
end

function activation.Sigmoid()
    return Module(sigmoid_forward)
end

function activation.Tanh()
    return Module(tanh_forward)
end

function activation.Softmax(axis)
    local layer = Module(softmax_forward)
    layer.axis = axis_option(axis)
    return layer
end

function activation.LogSoftmax(axis)
    local layer = Module(log_softmax_forward)
    layer.axis = axis_option(axis)
    return layer
end

return activation
