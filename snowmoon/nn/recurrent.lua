-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local binding = require("snowmoon.nn.parameter_binding")
local dtype = require("snowmoon.core.dtype")
local joining = require("snowmoon.ops.primitives.concat")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local parameter = require("snowmoon.nn.parameter")
local random = require("snowmoon.core.random")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local fields = { seed = true, device = true, bias = true }

local function zero(output)
    if output.count > 0 then
        local buffer = output.buffer
        memory.zero(buffer.data, buffer.device, output.count * dtype.resolve(buffer.dtype).bytes)
    end
end

registry.define{
    name = "recurrent_zero_state", arity = 1, parameters = 1, internal = true,
    shape = function(inputs, hidden) return { shape = { inputs[1].shape[1], hidden } } end,
    forward = { cpu = zero, cuda = zero },
}

local function state_for(input, supplied, batch, hidden, device, label)
    if supplied == nil then return registry.call("recurrent_zero_state", input, hidden) end
    local state = tensor.state(supplied)
    assert(state and state.buffer.device == device and state.buffer.dtype == "float32"
        and layout.same_shape(state.shape, { batch, hidden }),
        label .. " must be float32 with shape {batch, hidden_features} on the input device")
    return supplied
end

local function input_shape(self, input, rank)
    local source = tensor.state(input)
    assert(source and source.buffer.dtype == "float32", self._name .. " input must be a float32 tensor")
    local shape = source.shape
    local axes = rank == 3 and "{batch, time, input_features}" or "{batch, input_features}"
    assert(#shape == rank and shape[rank] == self._input_features, self._name .. " input shape must be " .. axes)
    return shape, source.buffer.device
end

local function affine(input, weight, bias)
    local output = input:matmul(weight)
    return bias and output + bias or output
end

local function gate(value, slot, width)
    return value:slice(2, (slot - 1) * width + 1, slot * width)
end

local function lstm_step(projected, recurrent, width, _, cell)
    local gates = projected + recurrent
    local input = gate(gates, 1, width):sigmoid()
    local forget = gate(gates, 2, width):sigmoid()
    local candidate = gate(gates, 3, width):tanh()
    local output = gate(gates, 4, width):sigmoid()
    cell = forget * cell + input * candidate
    return output * cell:tanh(), cell
end

local function gru_step(projected, recurrent, width, hidden)
    local reset = (gate(projected, 1, width) + gate(recurrent, 1, width)):sigmoid()
    local update = (gate(projected, 2, width) + gate(recurrent, 2, width)):sigmoid()
    local candidate = (gate(projected, 3, width) + reset * gate(recurrent, 3, width)):tanh()
    return (1 - update) * candidate + update * hidden
end

local function one_step(self, input, hidden, cell)
    local shape, device = input_shape(self, input, 2)
    local width = self._hidden_features
    hidden = state_for(input, hidden, shape[1], width, device, self._name .. " hidden state")
    if self._step == lstm_step then
        cell = state_for(input, cell, shape[1], width, device, self._name .. " cell state")
    end
    local projected = affine(input, self.weight_ih:transpose(1, 2), self.bias_ih)
    local recurrent = affine(hidden, self.weight_hh:transpose(1, 2), self.bias_hh)
    return self._step(projected, recurrent, width, hidden, cell)
end

local function sequence(self, input, hidden, cell)
    local shape, device = input_shape(self, input, 3)
    local width, time = self._hidden_features, shape[2]
    local step = self._step
    local lstm = step == lstm_step
    hidden = state_for(input, hidden, shape[1], width, device, self._name .. " hidden state")
    if lstm then cell = state_for(input, cell, shape[1], width, device, self._name .. " cell state") end
    local projected = affine(input, self.weight_ih:transpose(1, 2), self.bias_ih)
    if time == 0 then
        local output = projected:slice(3, 1, width)
        if lstm then return output, hidden, cell end
        return output, hidden
    end

    local recurrent_weight = self.weight_hh:transpose(1, 2)
    local chunks, outputs = {}, {}
    for index = 1, time do
        local recurrent = affine(hidden, recurrent_weight, self.bias_hh)
        local current = projected:select(2, index)
        hidden, cell = step(current, recurrent, width, hidden, cell)
        outputs[#outputs + 1] = hidden
        -- Bound the argument count of variadic stack for long sequences.
        if #outputs == 128 or index == time then
            chunks[#chunks + 1] = joining.stack(outputs, 2)
            outputs = {}
        end
    end
    local output = #chunks == 1 and chunks[1] or joining.concat(chunks, 2)
    if lstm then return output, hidden, cell end
    return output, hidden
end

local function forward_lstm(self, input, hidden, cell)
    assert((hidden == nil) == (cell == nil), self._name .. " expects both hidden and cell state or neither")
    return self._run(self, input, hidden, cell)
end

local function weights(rows, columns, draw, bound, device)
    local values = {}
    for index = 1, rows * columns do values[index] = (2 * draw() - 1) * bound end
    return parameter(values, { rows, columns }, device)
end

local function make(name, run, step, gates, input, hidden, options)
    assert(type(input) == "number" and input >= 1 and input % 1 == 0, name .. " input_features must be a positive integer")
    assert(type(hidden) == "number" and hidden >= 1 and hidden % 1 == 0, name .. " hidden_features must be a positive integer")
    local rows = gates * hidden
    assert(rows * math.max(input, hidden) < 2^51, name .. " weights exceed the tensor allocation range")
    if options == nil then options = {} end
    binding.options(options, fields, name)
    assert(options.bias == nil or type(options.bias) == "boolean", name .. " bias must be a boolean")
    local device = binding.device(options.device)
    local draw = options.seed == nil and math.random or random(options.seed)
    local bound = 1 / math.sqrt(hidden)
    local layer = Module(step == lstm_step and forward_lstm or run)
    layer._input_features, layer._hidden_features, layer._name = input, hidden, name
    layer._step, layer._run = step, run
    layer:register_parameter("weight_ih", weights(rows, input, draw, bound, device))
    layer:register_parameter("weight_hh", weights(rows, hidden, draw, bound, device))
    if options.bias ~= false then
        local settings = { device = device }
        layer:register_parameter("bias_ih", tensor.full({ rows }, 0, settings):requires_grad_())
        layer:register_parameter("bias_hh", tensor.full({ rows }, 0, settings):requires_grad_())
    end
    return layer
end

local recurrent = {}

function recurrent.LSTM(input, hidden, options)
    return make("LSTM", sequence, lstm_step, 4, input, hidden, options)
end

function recurrent.GRU(input, hidden, options)
    return make("GRU", sequence, gru_step, 3, input, hidden, options)
end

function recurrent.LSTMCell(input, hidden, options)
    return make("LSTMCell", one_step, lstm_step, 4, input, hidden, options)
end

function recurrent.GRUCell(input, hidden, options)
    return make("GRUCell", one_step, gru_step, 3, input, hidden, options)
end

return recurrent
