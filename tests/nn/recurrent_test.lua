-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local reference = require("tests.fixtures.recurrent")

local device = arg[1] or "cpu"
local options = { device = device, seed = 7 }
local tolerance = 2e-6
local parameters = { "weight_ih", "weight_hh", "bias_ih", "bias_hh" }

local function patterned(shape, offset)
    local count = 1
    for _, extent in ipairs(shape) do count = count * extent end
    local values = {}
    for i = 1, count do values[i] = ((i * 7 + offset * 5) % 19 - 9) / 16 end
    return sm.tensor(values, shape, { device = device })
end

local function matches(actual, expected)
    check.tensor(actual, expected:shape(), expected:to_table({ flat = true }), tolerance)
end

for _, name in ipairs({ "LSTM", "GRU" }) do
    local lstm = name == "LSTM"
    local layer, cell = sm.nn[name](2, 2, options), sm.nn[name .. "Cell"](2, 2, options)
    local expected = reference[name]
    sm.no_grad(function()
        for index, field in ipairs(parameters) do
            local value = patterned(layer[field]:shape(), index + 3)
            layer[field]:copy_(value)
            cell[field]:copy_(value)
        end
    end)

    local input = patterned({ 2, 3, 2 }, 1):requires_grad_()
    local initial_hidden = patterned({ 2, 2 }, 2):requires_grad_()
    local initial_cell = lstm and patterned({ 2, 2 }, 3):requires_grad_() or nil
    local output, hidden, state = layer(input, initial_hidden, initial_cell)
    check.tensor(output, { 2, 3, 2 }, expected.output, tolerance)
    check.tensor(hidden, { 2, 2 }, expected.hidden, tolerance)
    if lstm then check.tensor(state, { 2, 2 }, expected.cell, tolerance) else assert(state == nil) end

    local projection = hidden:matmul(sm.tensor({ 0.25, -0.5 }, nil, { device = device }))
    local targets = sm.tensor({ 0.14, -0.27 }, nil, { device = device })
    local loss = (output * patterned({ 2, 3, 2 }, 8)):sum() + sm.nn.mse_loss(projection, targets)
    if lstm then loss = loss + 0.2 * (state * state):sum() end
    check.tensor(loss, {}, expected.loss, tolerance)
    loss:backward()
    check.tensor(input.grad, { 2, 3, 2 }, expected.input_grad, tolerance)
    check.tensor(initial_hidden.grad, { 2, 2 }, expected.hidden_grad, tolerance)
    if lstm then check.tensor(initial_cell.grad, { 2, 2 }, expected.cell_grad, tolerance) end
    for _, field in ipairs(parameters) do
        check.tensor(layer[field].grad, layer[field]:shape(), expected[field], tolerance)
    end

    sm.no_grad(function()
        local first, h1, c1 = layer(input:slice(2, 1, 1), initial_hidden, initial_cell)
        local rest, h2, c2 = layer(input:slice(2, 2, 3), h1, c1)
        matches(sm.concat({ first, rest }, 2), output)
        matches(h2, hidden)
        if lstm then matches(c2, state) end

        local cell_hidden, cell_state = initial_hidden, initial_cell
        for time = 1, 3 do
            cell_hidden, cell_state = cell(input:select(2, time), cell_hidden, cell_state)
            matches(cell_hidden, output:select(2, time))
        end
        if lstm then matches(cell_state, state) end

        local zeros = sm.zeros({ 2, 2 }, { device = device })
        matches(layer(input), layer(input, zeros, lstm and zeros or nil))
        local empty, h0, c0 = layer(input:slice(2, 1, 0), initial_hidden, initial_cell)
        check.tensor(empty, { 2, 0, 2 }, {})
        assert(h0 == initial_hidden and c0 == initial_cell)
        check.tensor(layer(sm.zeros({ 0, 2, 2 }, { device = device })), { 0, 2, 2 }, {})

        local compiled = sm.jit(function(x, wi, wh, bi, bh)
            return layer.forward(setmetatable({ weight_ih = wi, weight_hh = wh, bias_ih = bi, bias_hh = bh },
                { __index = layer }), x)
        end)
        local result, compiled_hidden, compiled_state = compiled(input,
            layer.weight_ih, layer.weight_hh, layer.bias_ih, layer.bias_hh)
        local eager, eager_hidden, eager_state = layer(input)
        matches(result, eager)
        matches(compiled_hidden, eager_hidden)
        if lstm then matches(compiled_state, eager_state) end
    end)
    check.fails("input shape", function() layer(input:select(2, 1)) end)
    if lstm then
        check.fails("expects both hidden and cell state", function() layer(input, initial_hidden) end)
    end
    check.fails("hidden state", function() layer(input, input, initial_cell) end)

    local without_bias = sm.nn[name](1, 1, { device = device, bias = false })
    assert(#without_bias:parameters() == 2 and without_bias.bias_ih == nil and without_bias.bias_hh == nil)

    -- Default zero states support forward-mode differentiation.
    local direction = patterned({ 2, 3, 2 }, 9)
    local plain = input:detach()
    local function objective(x)
        return layer(x):sum()
    end
    local value, tangent = sm.jvp(objective, { plain }, { direction })
    local zeros = sm.zeros({ 2, 2 }, { device = device })
    local expected_value, expected_tangent = sm.jvp(function(x)
        return layer(x, zeros, lstm and zeros or nil):sum()
    end, { plain }, { direction })
    matches(value, expected_value)
    matches(tangent, expected_tangent)
    local step = 1e-3
    local high = objective(plain + step * direction)
    local low = objective(plain - step * direction)
    assert(math.abs(tangent:get() - (high:get() - low:get()) / (2 * step)) <= 2e-3,
        name .. " default-state JVP mismatch")
end

-- Exercise multiple output chunks and the zero-state path on a longer CPU sequence.
if device == "cpu" then
    sm.no_grad(function()
        local layer = sm.nn.GRU(1, 1, { seed = 4 })
        local input = sm.ones({ 2, 129, 1 })
        local output, h = layer(input)
        local first, carry = layer(input:slice(2, 1, 128))
        local second, final = layer(input:slice(2, 129, 129), carry)
        matches(output, sm.concat({ first, second }, 2))
        matches(h, final)
    end)
end

do
    local input_values = patterned({ 2, 3, 2 }, 1)
    for _, name in ipairs({ "LSTM", "GRU" }) do
        local layer = sm.nn[name](2, 2, { device = device, seed = 7 })
        local reference_layer = sm.nn[name](2, 2, { device = device, seed = 7 })
        local bf_input = sm.tensor(input_values:to_table({ flat = true }), { 2, 3, 2 }, { device = device })
            :cast("bfloat16"):requires_grad_()
        local bf_output, bf_hidden, bf_cell = layer(bf_input)
        assert(bf_output:dtype() == "bfloat16" and bf_hidden:dtype() == "bfloat16")
        if bf_cell ~= nil then assert(bf_cell:dtype() == "bfloat16") end
        local ref_input = bf_input:detach():cast("float32"):requires_grad_()
        local ref_output, ref_hidden, ref_cell = reference_layer(ref_input)
        assert((bf_output:cast("float32") - ref_output:cast("bfloat16"):cast("float32")):abs():max():get() == 0)
        assert((bf_hidden:cast("float32") - ref_hidden:cast("bfloat16"):cast("float32")):abs():max():get() == 0)
        bf_output:cast("float32"):sum():backward()
        assert(bf_input.grad and bf_input.grad:dtype() == "float32" and bf_input.grad:isfinite():all():get())
        assert(layer.weight_ih.grad and layer.weight_ih.grad:dtype() == "float32"
            and layer.weight_ih.grad:isfinite():all():get())
    end
    local stacked = sm.nn.LSTM(2, 2, { device = device, seed = 7, num_layers = 2, bidirectional = true })
    local bf_sequence = patterned({ 1, 3, 2 }, 2):cast("bfloat16")
    local output, hidden, cell = stacked(bf_sequence)
    assert(output:dtype() == "bfloat16" and hidden:dtype() == "bfloat16" and cell:dtype() == "bfloat16")
end
print("PASS " .. device .. " LSTM and GRU vs LibTorch, recurrent cells, input/state/parameter gradients, and JIT")
