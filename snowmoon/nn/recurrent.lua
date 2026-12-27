-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Dropout = require("snowmoon.nn.dropout")
local Module = require("snowmoon.nn.module")
local capture = require("snowmoon.core.capture")
local precision = require("snowmoon.core.precision")
local replay = require("snowmoon.core.replay")
local binding = require("snowmoon.nn.parameter_binding")
local dtype = require("snowmoon.core.dtype")
local joining = require("snowmoon.ops.primitives.concat")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local parameter = require("snowmoon.nn.parameter")
local random = require("snowmoon.core.random")
local registry = require("snowmoon.ops.registry")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local fields = { seed = true, device = true, bias = true, dtype = true }
local stacked_fields = { seed = true, device = true, bias = true, dtype = true,
    num_layers = true, bidirectional = true, dropout = true }

local function wide_parameter(value)
    if value ~= nil and value:dtype() == "bfloat16" then return value:cast("float32") end
    return value
end

local function zero(output)
    if output.count > 0 then
        local buffer = output.buffer
        memory.zero(buffer.data, buffer.device, output.count * dtype.resolve(buffer.dtype).bytes)
    end
end

registry.define{
    name = "recurrent_zero_state", arity = 1, parameters = 1, internal = true, float64 = true, jvp = false,
    shape = function(inputs, hidden) return { shape = { inputs[1].shape[1], hidden } } end,
    forward = { cpu = zero, cuda = zero },
}

registry.define{
    name = "recurrent_zero_states", arity = 1, parameters = 2, internal = true, float64 = true, jvp = false,
    shape = function(inputs, count, hidden)
        return { shape = { count, inputs[1].shape[1], hidden } }
    end,
    forward = { cpu = zero, cuda = zero },
}

local function state_for(input, supplied, batch, hidden, device, label)
    if supplied == nil then return registry.call("recurrent_zero_state", input, hidden) end
    local state = tensor.state(supplied)
    local format = tensor.state(input).buffer.dtype
    assert(state and state.buffer.device == device and state.buffer.dtype == format
        and (format == "float32" or format == "float64")
        and layout.same_shape(state.shape, { batch, hidden }),
        label .. " must match the input dtype with shape {batch, hidden_features} on the input device")
    return supplied
end

local function input_shape(self, input, rank)
    local source = tensor.state(input)
    assert(source and (source.buffer.dtype == "float32" or source.buffer.dtype == "float64"),
        self._name .. " input must be a float32 or float64 tensor")
    local shape = source.shape
    local axes = rank == 3 and "{batch, time, input_features}" or "{batch, input_features}"
    assert(#shape == rank and shape[rank] == self._input_features, self._name .. " input shape must be " .. axes)
    return shape, source.buffer.device
end

local function wide_arguments(count, args)
    for index = 1, count do
        local value = args[index]
        local state = value ~= nil and tensor.state(value) or nil
        if state and dtype.is_narrow_float(state.buffer.dtype) then
            args[index] = value:cast("float32")
        end
    end
    return args
end

local function pack_outputs(...)
    return { n = select("#", ...), ... }
end

local function run_wide(self, forward, input, args, count)
    local modes = precision.modes()
    if modes.activations ~= "float32" then
        modes = { matmul = modes.matmul, autocast = modes.autocast,
            activations = "float32", deterministic = modes.deterministic }
        return precision.restore_modes(modes, function()
            return pack_outputs(forward(self, input, unpack(args, 1, count)))
        end)
    end
    return pack_outputs(forward(self, input, unpack(args, 1, count)))
end

local function cast_outputs(outputs, target)
    for index = 1, outputs.n do
        local value = outputs[index]
        if value ~= nil and tensor.state(value) and value:dtype() ~= target then
            outputs[index] = value:cast(target)
        end
    end
    return unpack(outputs, 1, outputs.n)
end

local function activation_storage(input)
    local state = tensor.state(input)
    if state == nil then return nil end
    return precision.activation_storage(state.buffer.device, state.buffer.dtype,
        capture.current() ~= nil or replay.current() ~= nil
        or registry.higher_order() or registry.forward_active())
end

local bf16_wrappers = {}
local function wrap_bf16(forward)
    if bf16_wrappers[forward] then return bf16_wrappers[forward] end
    local wrapped = function(self, input, ...)
        local input_state = tensor.state(input)
        if input_state and dtype.is_narrow_float(input_state.buffer.dtype) then
            local count = select("#", ...)
            local args = wide_arguments(count, { ... })
            local outputs = run_wide(self, forward, input:cast("float32"), args, count)
            return cast_outputs(outputs, input_state.buffer.dtype)
        end
        local storage = activation_storage(input)
        if storage then
            local count = select("#", ...)
            local args = wide_arguments(count, { ... })
            local outputs = run_wide(self, forward, input, args, count)
            return cast_outputs(outputs, storage)
        end
        return forward(self, input, ...)
    end
    bf16_wrappers[forward] = wrapped
    return wrapped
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

local function rnn_step(projected, recurrent, width, hidden)
    return (projected + recurrent):tanh()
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
    local weight_ih, weight_hh = wide_parameter(self.weight_ih), wide_parameter(self.weight_hh)
    local projected = affine(input, weight_ih:transpose(1, 2), wide_parameter(self.bias_ih))
    local recurrent = affine(hidden, weight_hh:transpose(1, 2), wide_parameter(self.bias_hh))
    return self._step(projected, recurrent, width, hidden, cell)
end

local function sequence(self, input, hidden, cell)
    local shape, device = input_shape(self, input, 3)
    local width, time = self._hidden_features, shape[2]
    local step = self._step
    local lstm = step == lstm_step
    hidden = state_for(input, hidden, shape[1], width, device, self._name .. " hidden state")
    if lstm then cell = state_for(input, cell, shape[1], width, device, self._name .. " cell state") end
    local weight_ih, weight_hh = wide_parameter(self.weight_ih), wide_parameter(self.weight_hh)
    local projected = affine(input, weight_ih:transpose(1, 2), wide_parameter(self.bias_ih))
    if time == 0 then
        local output = projected:slice(3, 1, width)
        if lstm then return output, hidden, cell end
        return output, hidden
    end

    local recurrent_weight = weight_hh:transpose(1, 2)
    local bias_hh = wide_parameter(self.bias_hh)
    local chunks, outputs = {}, {}
    for index = 1, time do
        local recurrent = affine(hidden, recurrent_weight, bias_hh)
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

local function weights(rows, columns, draw, bound, device, format)
    local values = {}
    for index = 1, rows * columns do values[index] = (2 * draw() - 1) * bound end
    return parameter(values, { rows, columns }, device, format)
end

local function new_layer(name, run, step, gates, input, hidden, draw, device, use_bias, format)
    local rows = gates * hidden
    local layer = Module(wrap_bf16(step == lstm_step and forward_lstm or run))
    layer._input_features, layer._hidden_features, layer._name = input, hidden, name
    layer._step, layer._run = step, run
    layer._is_lstm = step == lstm_step
    layer.num_layers, layer.bidirectional, layer.dropout = 1, false, 0
    local bound = 1 / math.sqrt(hidden)
    layer:register_parameter("weight_ih", weights(rows, input, draw, bound, device, format))
    layer:register_parameter("weight_hh", weights(rows, hidden, draw, bound, device, format))
    if use_bias then
        local settings = { device = device, dtype = format }
        layer:register_parameter("bias_ih", tensor.full({ rows }, 0, settings):requires_grad_())
        layer:register_parameter("bias_hh", tensor.full({ rows }, 0, settings):requires_grad_())
    end
    return layer
end

local function reversed_time(value, time)
    if time <= 1 then return value end
    local chunks, outputs = {}, {}
    for index = time, 1, -1 do
        outputs[#outputs + 1] = value:select(2, index)
        if #outputs == 128 or index == 1 then
            chunks[#chunks + 1] = joining.stack(outputs, 2)
            outputs = {}
        end
    end
    return #chunks == 1 and chunks[1] or joining.concat(chunks, 2)
end

local function stacked_state(self, input, supplied, batch, label)
    local count, width = self._state_count, self._hidden_features
    local device = input:device()
    if supplied == nil then
        return registry.call("recurrent_zero_states", input, count, width)
    end
    local state = tensor.state(supplied)
    local format = tensor.state(input).buffer.dtype
    assert(state and state.buffer.device == device and state.buffer.dtype == format
        and (format == "float32" or format == "float64")
        and layout.same_shape(state.shape, { count, batch, width }),
        label .. " must match the input dtype with shape {" .. count .. ", batch, hidden_features} on the input device")
    return supplied
end

local function stacked_sequence(self, input, hidden, cell)
    local shape, device = input_shape(self, input, 3)
    local batch, time = shape[1], shape[2]
    local lstm = self._is_lstm
    hidden = stacked_state(self, input, hidden, batch, self._name .. " hidden state")
    if lstm then cell = stacked_state(self, input, cell, batch, self._name .. " cell state") end

    local layer_input = input
    local final_hidden, final_cell = {}, {}
    local slot = 0
    for layer_index = 1, self._layers_count do
        local forward_state = hidden:select(1, slot + 1)
        local forward_cell = lstm and cell:select(1, slot + 1) or nil
        local forward_output, forward_hidden, forward_cell_out
        if lstm then
            forward_output, forward_hidden, forward_cell_out =
                self._forward_layers[layer_index](layer_input, forward_state, forward_cell)
        else
            forward_output, forward_hidden = self._forward_layers[layer_index](layer_input, forward_state)
        end
        slot = slot + 1
        final_hidden[#final_hidden + 1] = forward_hidden
        if lstm then final_cell[#final_cell + 1] = forward_cell_out end
        local output = forward_output

        if self._bidirectional then
            local reverse_state = hidden:select(1, slot + 1)
            local reverse_cell = lstm and cell:select(1, slot + 1) or nil
            local reverse_input = reversed_time(layer_input, time)
            local reverse_output, reverse_hidden, reverse_cell_out
            if lstm then
                reverse_output, reverse_hidden, reverse_cell_out =
                    self._reverse_layers[layer_index](reverse_input, reverse_state, reverse_cell)
            else
                reverse_output, reverse_hidden = self._reverse_layers[layer_index](reverse_input, reverse_state)
            end
            slot = slot + 1
            final_hidden[#final_hidden + 1] = reverse_hidden
            if lstm then final_cell[#final_cell + 1] = reverse_cell_out end
            output = joining.concat({ output, reversed_time(reverse_output, time) }, 3)
        end

        if self._dropouts and layer_index < self._layers_count then
            output = self._dropouts[layer_index](output)
        end
        layer_input = output
    end

    local result_hidden = joining.stack(final_hidden, 1)
    if lstm then return layer_input, result_hidden, joining.stack(final_cell, 1) end
    return layer_input, result_hidden
end

local function stacked_lstm_forward(self, input, hidden, cell)
    assert((hidden == nil) == (cell == nil), self._name .. " expects both hidden and cell state or neither")
    return stacked_sequence(self, input, hidden, cell)
end

local function stacked_gru_forward(self, input, hidden)
    return stacked_sequence(self, input, hidden, nil)
end

local function next_seed(draw)
    local seed = math.floor(draw() * 2147483646) + 1
    if seed < 1 then return 1 end
    if seed > 2147483646 then return 2147483646 end
    return seed
end

local function make(name, run, step, gates, input, hidden, options, allow_stacked)
    assert(type(input) == "number" and input >= 1 and input % 1 == 0, name .. " input_features must be a positive integer")
    assert(type(hidden) == "number" and hidden >= 1 and hidden % 1 == 0, name .. " hidden_features must be a positive integer")
    local rows = gates * hidden
    assert(rows * math.max(input, hidden) < 2^51, name .. " weights exceed the tensor allocation range")
    if options == nil then options = {} end
    binding.options(options, allow_stacked and stacked_fields or fields, name)
    assert(options.bias == nil or type(options.bias) == "boolean", name .. " bias must be a boolean")
    local format = options.dtype or "float32"
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        name .. " dtype must be float32 or bfloat16 or float64")
    local layers, bidirectional, dropout = 1, false, 0
    if allow_stacked then
        layers = options.num_layers == nil and 1 or options.num_layers
        if options.bidirectional ~= nil then bidirectional = options.bidirectional end
        dropout = options.dropout == nil and 0 or options.dropout
        assert(type(layers) == "number" and layers >= 1 and layers % 1 == 0 and layers < 2^31,
            name .. " num_layers must be a positive integer")
        assert(type(bidirectional) == "boolean", name .. " bidirectional must be a boolean")
        assert(type(dropout) == "number" and dropout >= 0 and dropout < 1,
            name .. " dropout must be a number in [0, 1)")
    end
    local device = binding.device(options.device)
    local draw = options.seed == nil and math.random or random(options.seed)
    local use_bias = options.bias ~= false

    if layers == 1 and not bidirectional then
        local layer = new_layer(name, run, step, gates, input, hidden, draw, device, use_bias, format)
        layer.dropout = dropout
        return layer
    end

    local parent = Module(wrap_bf16(step == lstm_step and stacked_lstm_forward or stacked_gru_forward))
    parent._name, parent._input_features, parent._hidden_features = name, input, hidden
    parent._step, parent._run, parent._is_lstm = step, run, step == lstm_step
    parent._layers_count = layers
    parent._bidirectional = bidirectional
    parent._state_count = layers * (bidirectional and 2 or 1)
    parent.num_layers, parent.bidirectional, parent.dropout = layers, bidirectional, dropout
    local forward_layers, reverse_layers = {}, {}
    for layer_index = 1, layers do
        local layer_input = layer_index == 1 and input or (bidirectional and 2 * hidden or hidden)
        local forward_layer = new_layer(name, run, step, gates, layer_input, hidden, draw, device, use_bias, format)
        parent:register_module("layer" .. layer_index, forward_layer)
        forward_layers[layer_index] = forward_layer
        if bidirectional then
            local reverse_layer = new_layer(name, run, step, gates, layer_input, hidden, draw, device, use_bias, format)
            parent:register_module("layer" .. layer_index .. "_reverse", reverse_layer)
            reverse_layers[layer_index] = reverse_layer
        end
    end
    local dropouts
    if dropout > 0 and layers > 1 then
        dropouts = {}
        for layer_index = 1, layers - 1 do
            local drop = Dropout(dropout, { seed = next_seed(draw) })
            parent:register_module("dropout" .. layer_index, drop)
            dropouts[layer_index] = drop
        end
    end
    parent._forward_layers, parent._reverse_layers, parent._dropouts = forward_layers, reverse_layers, dropouts
    return parent
end

local recurrent = {}

function recurrent.LSTM(input, hidden, options)
    return make("LSTM", sequence, lstm_step, 4, input, hidden, options, true)
end

function recurrent.GRU(input, hidden, options)
    return make("GRU", sequence, gru_step, 3, input, hidden, options, true)
end

function recurrent.LSTMCell(input, hidden, options)
    return make("LSTMCell", one_step, lstm_step, 4, input, hidden, options, false)
end

function recurrent.GRUCell(input, hidden, options)
    return make("GRUCell", one_step, gru_step, 3, input, hidden, options, false)
end

function recurrent.RNN(input, hidden, options)
    return make("RNN", sequence, rnn_step, 1, input, hidden, options, true)
end

function recurrent.RNNCell(input, hidden, options)
    return make("RNNCell", one_step, rnn_step, 1, input, hidden, options, false)
end

return recurrent
