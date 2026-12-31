-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local memory = require("snowmoon.core.memory")
local random = require("snowmoon.core.random")
local tape = require("snowmoon.autograd.tape")
local backward = require("snowmoon.autograd.backward")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "expected cpu or cuda")

local function check_single_use_graph()
    local input = sm.tensor({ 2 }, {}, { device = device, requires_grad = true })
    local shared = input * input
    local saved = shared + input
    local function intermediates_count(values)
        local count = 0
        for _ in pairs(values) do count = count + 1 end
        return count
    end
    tape.single_use({ input }, function()
        local weak = setmetatable({}, { __mode = "k" })
        local function build()
            local value = input * input
            weak[value] = true
            for _ = 1, 12 do
                value = value + input
                weak[value] = true
            end
            return value * 3
        end
        local result = build()
        assert(intermediates_count(weak) == 13)
        backward.apply_with_midpoint(result, nil, function()
            memory.collect()
            local remaining = intermediates_count(weak)
            assert(remaining > 0 and remaining < 13, "backward did not release any finished activations")
        end)
        memory.collect()
        assert(next(weak) == nil and result:get() == 84)
        assert(input.grad:get() == 48)
        check.fails("already consumed", function() result:backward() end)
    end)
    tape.single_use({ input }, function()
        local factor = sm.tensor({ 3 }, {}, { device = device })
        local loss = input * factor
        factor:set_(4)
        check.fails("saved input 2 was modified in place", function() loss:backward() end)
        assert(input.grad:get() == 48)
    end)
    saved:backward(nil, { retain_graph = true })
    saved:backward()
    assert(input.grad:get() == 58 and shared:requires_grad())
    tape.single_use({ input }, function()
        local result = ((input + 1) * 2 + input) * 3
        local collections = 0
        backward.apply_with_collections(result, nil, function()
            collections = collections + 1
            memory.collect()
        end, { 1 / 3, 2 / 3 })
        assert(collections == 2 and input.grad:get() == 67)
    end)
end

local function check_backward_lifetime()
    local x = sm.tensor({ 2 }, {}, { device = device, requires_grad = true })
    local function heads()
        local shared = x * x
        return shared * 3, shared * 5
    end

    local a, b = heads()
    local total = a + b
    total:backward()
    local combined = x.grad:get()
    assert(combined == 32)

    x:zero_grad()
    a, b = heads()
    a:backward(nil, { retain_graph = true })
    b:backward()
    assert(x.grad:get() == combined)

    x:zero_grad()
    a, b = heads()
    local independent = x * 7
    local blocked = b + independent
    a:backward()
    local first_grad = x.grad
    check.fails("retain_graph = true", function() blocked:backward() end)
    check.fails("already consumed", function() a:backward() end)
    assert(x.grad == first_grad and x.grad:get() == 12)
    independent:backward()
    local fresh = x * 11
    fresh:backward()
    assert(x.grad:get() == 30)

    local weak = setmetatable({}, { __mode = "k" })
    local function build()
        local activation = x * x
        weak[activation] = true
        return activation * activation
    end
    local loss = build()
    memory.collect()
    assert(next(weak) ~= nil)
    check.fails("retain_graph must be a boolean", function() loss:backward(nil, { retain_graph = 1 }) end)
    loss:backward(nil, { retain_graph = true })
    memory.collect()
    assert(next(weak) ~= nil)
    loss:backward(nil, { retain_graph = false })
    memory.collect()
    assert(next(weak) == nil and loss:get() == 16)
end

local function check_select_gradients()
    local base = sm.tensor({ 0, 0, 1, 2, 3, 4, 5, 6 }, { 4, 2 }, { device = device })
    local input = base:slice(1, 2, 4):requires_grad_()
    local seed_base = sm.tensor({ 9, 2, 8, 4 }, { 2, 2 }, { device = device })
    local seed = seed_base:select(2, 2)
    local output = input:select(1, 1) + input:select(1, 1) + input:select(1, 3)
    local _, allocations = check.allocations(function() output:backward(seed, { retain_graph = true }) end)
    check.tensor(input.grad:to("cpu"), { 3, 2 }, { 4, 8, 0, 0, 2, 4 })
    local first_grad = input.grad
    output:backward(seed)
    check.tensor(input.grad:to("cpu"), { 3, 2 }, { 8, 16, 0, 0, 4, 8 })
    check.tensor(first_grad:to("cpu"), { 3, 2 }, { 4, 8, 0, 0, 2, 4 })

    local mixed = base:slice(1, 2, 4):requires_grad_()
    local row, total = mixed:select(1, 1), mixed:sum(1)
    local row_first, total_first = row + total, total + row
    row_first:backward(seed, { retain_graph = true })
    total_first:backward(seed)
    check.tensor(mixed.grad:to("cpu"), { 3, 2 }, { 8, 16, 4, 8, 4, 8 })
    check.tensor(seed_base:to("cpu"), { 2, 2 }, { 9, 2, 8, 4 })
    assert(seed_base:version() == 0, "backward modified the caller's seed storage")
    local limit = device == "cuda" and 2 or 5
    assert(allocations <= limit, ("three selections requested %d tensors, expected at most %d"):format(allocations, limit))

    local packed_seed = sm.tensor({ 9, 8, 2, 4 }, { 2, 2 }, { device = device }):select(1, 2)
    for _, shape in ipairs({ { 2, 2, 1, 1, 2 }, { 2, 2, 1, 1, 1, 2 } }) do
        local packed = base:reshape(shape):requires_grad_()
        local view = packed:select(2, 2)
        local incoming_shape = view:shape()
        incoming_shape[1] = 1
        local incoming = packed_seed:reshape(incoming_shape):expand(view:shape())
        local _, requests = check.allocations(function() view:backward(incoming) end)
        check.tensor(packed.grad:to("cpu"), shape, { 0, 0, 2, 4, 0, 0, 2, 4 })
        local budget = device == "cuda" and #shape == 5 and 2 or 3
        assert(requests <= budget, "selection used an unexpected gradient temporary")
    end
end

local left_shape, right_shape, output_shape = { 3, 4 }, { 1, 3 }, { 2, 3 }
local weights = { 0.25, -0.5, 0.75, -1, 0.625, 0.125 }
local upstream = sm.tensor(weights, output_shape, { device = device })
local operations = { "add", "sub", "mul", "tanh" }

local function scalar_graph(graph, left, right)
    local values = { left, right }
    for _, node in ipairs(graph) do
        local name, a, b = node[1], values[node[2]], values[node[3]]
        local value
        if name == "add" then value = a + b
        elseif name == "sub" then value = a - b
        elseif name == "mul" then value = a * b
        else value = math.tanh(a) end
        values[#values + 1] = value
    end
    return values[#values] * values[3] + left + right
end

local function run(seed)
    local draw = random(seed)
    local function integer(high) return 1 + math.floor(draw() * high) end
    local function samples(count)
        local values = {}
        for index = 1, count do values[index] = (integer(9) - 5) / 16 end
        return values
    end
    local left_values, right_values = samples(12), samples(3)
    local graph = { { "mul", 1, 2 } }
    for index = 4, 9 do
        graph[#graph + 1] = { operations[integer(#operations)], index - 1, integer(index - 1) }
    end

    local function objective(left, right)
        local values = { left:slice(2, 2, 4, 2):transpose(1, 2), right:expand(output_shape) }
        for _, node in ipairs(graph) do
            local name, a, b = node[1], values[node[2]], values[node[3]]
            values[#values + 1] = name == "tanh" and a:tanh() or sm[name](a, b)
        end
        return values[#values] * values[3] + values[1] + values[2]
    end

    local function reference()
        local result = {}
        for row = 1, 2 do
            for column = 1, 3 do
                result[#result + 1] = scalar_graph(graph, left_values[(column - 1) * 4 + row * 2], right_values[column])
            end
        end
        return result
    end

    local function reference_loss()
        local loss = 0
        for index, value in ipairs(reference()) do loss = loss + weights[index] * value end
        return loss
    end

    local function finite_difference(values)
        local step, gradients = 1e-5, {}
        for index, value in ipairs(values) do
            values[index] = value + step
            local upper = reference_loss()
            values[index] = value - step
            gradients[index] = (upper - reference_loss()) / (2 * step)
            values[index] = value
        end
        return gradients
    end

    local left = sm.tensor(left_values, left_shape, { device = device, requires_grad = true })
    local right = sm.tensor(right_values, right_shape, { device = device, requires_grad = true })
    local expected_left, expected_right = finite_difference(left_values), finite_difference(right_values)
    local tolerance = 2e-6
    local output = objective(left, right)
    check.tensor(output:to("cpu"), output_shape, reference(), tolerance)
    output:backward(upstream)
    check.tensor(left.grad:to("cpu"), left_shape, expected_left, tolerance)
    check.tensor(right.grad:to("cpu"), right_shape, expected_right, tolerance)

    local grad_left, grad_right = sm.grad(function(a, b) return (objective(a, b) * upstream):sum() end)(left, right)
    check.tensor(grad_left:to("cpu"), left_shape, expected_left, tolerance)
    check.tensor(grad_right:to("cpu"), right_shape, expected_right, tolerance)
end

local count, start = tonumber(arg[2] or "64"), tonumber(arg[3] or "9137")
assert(count and count > 0 and count % 1 == 0 and start and start % 1 == 0, "expected a case count and seed")
for seed = start, start + count - 1 do
    local ok, problem = pcall(run, seed)
    assert(ok, ("%s autograd graph seed %d: %s"):format(device, seed, tostring(problem)))
end
print(("PASS %s %d composed autograd graphs against plain Lua finite differences (seed %d)"):format(device, count, start))
check_select_gradients()
print(("PASS %s select gradients accumulate with shared seeds, offset views, and repeated backward"):format(device))
check_single_use_graph()
print(("PASS %s single-use backward releases activations and preserves other tapes"):format(device))
check_backward_lifetime()
print(("PASS %s backward lifetime, shared branches, retained activations, and fresh accumulation"):format(device))
