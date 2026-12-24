-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local nn = sm.nn
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }
local tolerance = 2e-6

local function reverse_time(value, time)
    if time <= 1 then return value end
    local chunks, outputs = {}, {}
    for index = time, 1, -1 do
        outputs[#outputs + 1] = value:select(2, index)
        if #outputs == 128 or index == 1 then
            chunks[#chunks + 1] = sm.stack(outputs, 2)
            outputs = {}
        end
    end
    return #chunks == 1 and chunks[1] or sm.concat(chunks, 2)
end

local function extract(state, prefix)
    local result = {}
    local needle = prefix .. "."
    for name, value in pairs(state) do
        if name:sub(1, #needle) == needle then result[name:sub(#needle + 1)] = value end
    end
    return result
end

local function close(actual, expected, label)
    assert((actual - expected):abs():max():get() <= tolerance,
        label .. " differs: " .. tostring((actual - expected):abs():max():get()))
end

for _, kind in ipairs({ "LSTM", "GRU" }) do
    local lstm = kind == "LSTM"
    local state_shape = { 4, 2, 4 }
    local model = nn[kind](3, 4, { device = device, num_layers = 2, bidirectional = true, seed = 31 })
    assert(model.num_layers == 2 and model.bidirectional == true and model.dropout == 0)
    local state = model:state_dict()
    local forward1 = nn[kind](3, 4, options)
    local reverse1 = nn[kind](3, 4, options)
    local forward2 = nn[kind](8, 4, options)
    local reverse2 = nn[kind](8, 4, options)
    forward1:load_state_dict(extract(state, "layer1"))
    reverse1:load_state_dict(extract(state, "layer1_reverse"))
    forward2:load_state_dict(extract(state, "layer2"))
    reverse2:load_state_dict(extract(state, "layer2_reverse"))
    local components = {
        { "layer1", forward1 }, { "layer1_reverse", reverse1 },
        { "layer2", forward2 }, { "layer2_reverse", reverse2 },
    }

    local function manual(input, hidden, cell)
        local f1, r1 = components[1][2], components[2][2]
        local f2, r2 = components[3][2], components[4][2]
        local f1o, f1h, f1c = f1(input, hidden:select(1, 1), cell and cell:select(1, 1))
        local r1o, r1h, r1c = r1(reverse_time(input, 5), hidden:select(1, 2), cell and cell:select(1, 2))
        local first = sm.concat({ f1o, reverse_time(r1o, 5) }, 3)
        local f2o, f2h, f2c = f2(first, hidden:select(1, 3), cell and cell:select(1, 3))
        local r2o, r2h, r2c = r2(reverse_time(first, 5), hidden:select(1, 4), cell and cell:select(1, 4))
        local output = sm.concat({ f2o, reverse_time(r2o, 5) }, 3)
        local hidden_out = sm.stack({ f1h, r1h, f2h, r2h }, 1)
        local cell_out = lstm and sm.stack({ f1c, r1c, f2c, r2c }, 1) or nil
        return output, hidden_out, cell_out
    end

    local input = sm.randn({ 2, 5, 3 }, sm.random.generator(1), options):requires_grad_()
    local hidden = sm.randn(state_shape, sm.random.generator(2), options):requires_grad_()
    local cell = lstm and sm.randn(state_shape, sm.random.generator(3), options):requires_grad_() or nil
    local output, final_hidden, final_cell = model(input, hidden, cell)
    local manual_input = input:detach():requires_grad_()
    local manual_hidden = hidden:detach():requires_grad_()
    local manual_cell = lstm and cell:detach():requires_grad_() or nil
    local manual_output, manual_hidden_out, manual_cell_out = manual(manual_input, manual_hidden, manual_cell)
    close(output, manual_output, kind .. " stacked output")
    close(final_hidden, manual_hidden_out, kind .. " stacked hidden state")
    if lstm then close(final_cell, manual_cell_out, kind .. " stacked cell state") end
    assert(output:shape()[1] == 2 and output:shape()[2] == 5 and output:shape()[3] == 8)
    assert(final_hidden:shape()[1] == 4 and final_hidden:shape()[2] == 2 and final_hidden:shape()[3] == 4)

    local output_weights = sm.randn({ 2, 5, 8 }, sm.random.generator(4), options)
    local hidden_weights = sm.randn(state_shape, sm.random.generator(5), options)
    local cell_weights = lstm and sm.randn(state_shape, sm.random.generator(6), options) or nil
    local function objective(out, h, c)
        local loss = (out * output_weights):sum() + (h * hidden_weights):sum()
        if lstm then loss = loss + 0.25 * (c * cell_weights):sum() end
        return loss
    end
    objective(output, final_hidden, final_cell):backward()
    objective(manual_output, manual_hidden_out, manual_cell_out):backward()
    close(input.grad, manual_input.grad, kind .. " stacked input gradient")
    close(hidden.grad, manual_hidden.grad, kind .. " stacked hidden gradient")
    if lstm then close(cell.grad, manual_cell.grad, kind .. " stacked cell gradient") end
    for _, entry in ipairs(components) do
        local child = model[entry[1]]
        for _, field in ipairs({ "weight_ih", "weight_hh", "bias_ih", "bias_hh" }) do
            close(child[field].grad, entry[2][field].grad, kind .. " " .. entry[1] .. "." .. field .. " gradient")
        end
    end

    local copy = nn[kind](3, 4, { device = device, num_layers = 2, bidirectional = true, seed = 99 })
    copy:load_state_dict(model:state_dict())
    copy:eval()
    local evaluate = sm.no_grad(function()
        local actual_output, actual_hidden, actual_cell = copy(input:detach(), hidden:detach(), cell and cell:detach())
        local expected_output, expected_hidden, expected_cell = manual(manual_input:detach(), manual_hidden:detach(),
            manual_cell and manual_cell:detach())
        close(actual_output, expected_output, kind .. " state_dict output")
        close(actual_hidden, expected_hidden, kind .. " state_dict hidden")
        if lstm then close(actual_cell, expected_cell, kind .. " state_dict cell") end
    end)

    -- Explicit zero states match the default state path.
    sm.no_grad(function()
        local zeros = sm.zeros(state_shape, options)
        local first = model(input:detach())
        local second = model(input:detach(), zeros, lstm and zeros:clone() or nil)
        close(first, second, kind .. " default states")
    end)
    do
        local direction = sm.randn(input:shape(), sm.random.generator(19), options)
        local function objective(value)
            return model(value):sum()
        end
        local value, tangent = sm.jvp(objective, { input:detach() }, { direction })
        local zeros = sm.zeros(state_shape, options)
        local expected_value, expected_tangent = sm.jvp(function(value)
            return model(value, zeros, lstm and zeros:clone() or nil):sum()
        end, { input:detach() }, { direction })
        close(value, expected_value, kind .. " default-state JVP value")
        close(tangent, expected_tangent, kind .. " default-state JVP tangent")
    end

    -- The public outputs support empty time slices and preserve the initial hidden state shape.
    sm.no_grad(function()
        local empty = sm.zeros({ 2, 0, 3 }, options)
        local empty_out, empty_hidden, empty_cell = model(empty)
        assert(empty_out:shape()[1] == 2 and empty_out:shape()[2] == 0 and empty_out:shape()[3] == 8)
        assert(empty_hidden:shape()[1] == 4 and empty_hidden:shape()[2] == 2 and empty_hidden:shape()[3] == 4)
        if lstm then assert(empty_cell:shape()[1] == 4) end
    end)

    -- Unidirectional stacks concatenate across time chunks exactly.
    local unidirectional = nn[kind](3, 4, { device = device, num_layers = 2, seed = 32 })
    local long = sm.randn({ 2, 6, 3 }, sm.random.generator(7), options)
    local full_output, full_hidden, full_cell = unidirectional(long)
    local first_output, first_hidden, first_cell = unidirectional(long:slice(2, 1, 2))
    local second_output, second_hidden, second_cell =
        unidirectional(long:slice(2, 3, 6), first_hidden, first_cell)
    close(sm.concat({ first_output, second_output }, 2), full_output, kind .. " chunked output")
    close(second_hidden, full_hidden, kind .. " chunked hidden")
    if lstm then close(second_cell, full_cell, kind .. " chunked cell") end

    -- Dropout is active only in training mode between layers and disappears in eval.
    local regularization = nn[kind](3, 4, { device = device, num_layers = 2, dropout = 0.5, seed = 41 })
    regularization:train()
    local regularized = regularization(long)
    local regularized_again = regularization(long)
    assert((regularized - regularized_again):abs():max():get() > 1e-6, kind .. " dropout did not vary outputs")
    regularization:eval()
    local eval_one = regularization(long)
    local eval_two = regularization(long)
    close(eval_one, eval_two, kind .. " eval dropout")
    local eval_manual = nn[kind](3, 4, { device = device, num_layers = 2, seed = 41 })
    eval_manual:load_state_dict(regularization:state_dict())
    local manual_first = eval_manual.layer1(long)
    local manual_second = eval_manual.layer2(manual_first)
    close(eval_one, manual_second, kind .. " eval manual stack")

    -- JIT replay covers stacked modules and eval dropout paths.
    sm.no_grad(function()
        local compiled = sm.jit(model)
        local compiled_output, compiled_hidden, compiled_cell
        local eager_output, eager_hidden, eager_cell
        if lstm then
            compiled_output, compiled_hidden, compiled_cell =
                compiled(input:detach(), hidden:detach(), cell:detach())
            eager_output, eager_hidden, eager_cell = model(input:detach(), hidden:detach(), cell:detach())
        else
            compiled_output, compiled_hidden = compiled(input:detach(), hidden:detach())
            eager_output, eager_hidden = model(input:detach(), hidden:detach())
        end
        close(compiled_output, eager_output, kind .. " JIT output")
        close(compiled_hidden, eager_hidden, kind .. " JIT hidden")
        if lstm then close(compiled_cell, eager_cell, kind .. " JIT cell") end
        local compiled_dropout = sm.jit(regularization)
        close(compiled_dropout(long), eval_one, kind .. " JIT eval dropout")
    end)

    -- Constructor and state validation.
    local single = nn[kind](2, 2, options)
    assert(single.weight_ih ~= nil and single.num_layers == 1 and single.bidirectional == false)
    check.fails("num_layers must be a positive integer", function()
        nn[kind](2, 2, { device = device, num_layers = 0 })
    end)
    check.fails("bidirectional must be a boolean", function()
        nn[kind](2, 2, { device = device, bidirectional = "yes" })
    end)
    check.fails("dropout must be a number in [0, 1)", function()
        nn[kind](2, 2, { device = device, num_layers = 2, dropout = 1 })
    end)
    local small = sm.zeros({ 2, 2, 4 }, options)
    check.fails("hidden state", function() model(long, small, lstm and small or nil) end)
    if lstm then
        check.fails("expects both hidden and cell state or neither", function() model(input, hidden) end)
    end
    check.fails("unknown " .. kind .. "Cell option: num_layers", function()
        nn[kind .. "Cell"](2, 2, { device = device, num_layers = 2 })
    end)
end

print("PASS " .. device .. " stacked and bidirectional LSTM/GRU layers, manual parity, dropout, and JIT")
