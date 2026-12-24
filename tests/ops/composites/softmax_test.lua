-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function reference(input, axis)
    local weights = (input - input:max(axis, true)):exp()
    return weights / weights:sum(axis, true)
end

local function parity(input, axis)
    local eager, original = check.allocations(reference, input, axis)
    local fused, current = check.allocations(sm.nn.softmax, input, axis)
    assert(original == 5 and current == 1, "softmax did not fuse")
    assert(fused:numel() == eager:numel() and (fused - eager):abs():max():get() == 0)
end

local function row_gradient(width)
    local values, direction = {}, {}
    for i = 1, 3 * width do values[i] = i % 7 end
    for i = 1, 2 * width do direction[i] = ((i * 17) % 13) - 6 end
    values[width + 2] = -math.huge
    local input = sm.tensor(values, { 3, width }, { device = "cuda" }):slice(1, 2, 3):requires_grad_()
    local seed = sm.tensor(direction, { width, 2 }, { device = "cuda" }):transpose(1, 2)
    local output, expected = sm.nn.softmax(input), reference(input, 2)
    assert((output - expected):abs():max():get() <= 1e-7, "softmax row output differs from composition")
    output:backward(seed)
    local actual = input.grad
    input:zero_grad()
    expected:backward(seed)
    assert((actual - input.grad):abs():max():get() <= 2e-7, "softmax row gradient differs from composition")
end

local function log_probabilities(tensor)
    local log_softmax = sm.nn.log_softmax
    local logits = tensor({ 1000, 1000, 1000, -1000 }, { 2, 2 })
    local log_half = -math.log(2)
    check.tensor(log_softmax(logits), { 2, 2 }, { log_half, log_half, 0, -2000 }, 1e-6)
    check.tensor(log_softmax(logits):exp():sum(2), { 2 }, { 1, 1 }, 1e-6)
    check.tensor(log_softmax(tensor({ 3 }, {})), {}, { 0 })
    check.tensor(log_softmax(tensor({}, { 0, 2 })), { 0, 2 }, {})
    check.fails("non-empty reduction dimension", function() log_softmax(tensor({}, { 2, 0 })) end)
    check.fails("dimension out of range", function() log_softmax(logits, 3) end)
    check.fails("requires float32", function() log_softmax(logits:cast("bfloat16")) end)

    local masked = tensor({ 0, -math.huge }, { 1, 2 })
    check.tensor(log_softmax(masked), { 1, 2 }, { 0, -math.huge })
    local strided = tensor({ -1, 2, 3, -2, 0, 1 }, { 2, 3 }):transpose(1, 2)
    local normalize_rows = function(input) return log_softmax(input, 1) end
    check.tensor(normalize_rows(strided):exp():sum(1), { 2 }, { 1, 1 }, 1e-6)
    check.gradient(normalize_rows, { strided })
    check.gradient(sm.jit(normalize_rows), { strided })
end

return function(device)
    local function tensor(values, shape, tracked)
        return sm.tensor(values, shape, { device = device, requires_grad = tracked })
    end

    log_probabilities(tensor)
    local rank_two = tensor({ 10000, 9999, -10000, -10000 }, { 2, 2 })
    local probability = 1 / (1 + math.exp(-1))
    check.tensor(sm.nn.softmax(rank_two):to("cpu"), { 2, 2 }, { probability, 1 - probability, 0.5, 0.5 }, 1e-6)
    local input = tensor({ -1, 2, 3, -2 }, { 2, 2 })
    local strided = tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }, { 2, 2, 3 })
        :select(1, 2):transpose(1, 2)
    parity(rank_two, 2)
    parity(strided, 1)
    parity(strided, 2)
    parity(input:select(1, 1):expand({ 2, 2 }), 1)
    parity(tensor({ 3 }, {}), nil)
    check.tensor(sm.nn.softmax(tensor({}, { 0, 2 })), { 0, 2 }, {})
    check.fails("non-empty reduction dimension", function() sm.nn.softmax(tensor({}, { 2, 0 })) end)
    check.fails("dimension out of range", function() sm.nn.softmax(input, 3) end)

    local inf = math.huge
    local nonfinite = tensor({ 0, -inf, -inf, -inf, inf, 0, 0 / 0, 0 }, { 4, 2 })
    local result = sm.nn.softmax(nonfinite)
    assert(result:get(1, 1) == 1 and result:get(1, 2) == 0)
    for row = 2, 4 do
        for column = 1, 2 do
            local value = result:get(row, column)
            assert(value ~= value, "expected non-finite softmax to propagate NaN")
        end
    end

    check.gradient(sm.nn.softmax, { input })
    do
        local point = tensor({ 0.2, -0.4, 0.7, 0.1, -0.3, 0.5, 0.2, -0.1,
            -0.2, 0.6, -0.5, 0.3, 0.4, -0.1, 0.2, 0.8 }, { 2, 8 })
        local direction = tensor({ 0.1, 0.2, -0.1, 0.3, 0.2, -0.1, 0.3, 0.1,
            -0.2, 0.1, 0.3, -0.1, 0.2, 0.4, -0.3, 0.1 }, { 2, 8 })
        local function objective(value)
            local output = sm.nn.softmax(value, 2)
            return (output * output * output):sum()
        end
        local first = sm.grad(objective)
        local reverse = sm.grad(function(value)
            return (first(value) * direction):sum()
        end)(point)
        local _, mixed = sm.jvp(first, { point }, { direction })
        assert((reverse - mixed):abs():max():get() <= 1e-4,
            "softmax jvp(grad) differs from grad(grad)")
        local function log_objective(value)
            local output = sm.nn.log_softmax(value, 2)
            return (output * output * output):sum()
        end
        local log_first = sm.grad(log_objective)
        local log_reverse = sm.grad(function(value)
            return (log_first(value) * direction):sum()
        end)(point)
        local _, log_mixed = sm.jvp(log_first, { point }, { direction })
        assert((log_reverse - log_mixed):abs():max():get() <= 1e-4,
            "log_softmax jvp(grad) differs from grad(grad)")
        if device == "cpu" then
            local stale = tensor({ 0.2, -0.4, 0.7, 0.1, -0.3, 0.5, 0.2, -0.1,
                -0.2, 0.6, -0.5, 0.3, 0.4, -0.1, 0.2, 0.8 }, { 2, 8 }, true)
            local output = sm.nn.log_softmax(stale, 2)
            sm.no_grad(function() stale:set_(9, 1, 1) end)
            check.fails("saved input 1 was modified in place", function() output:sum():backward() end)
        end
    end
    local captured = sm.jit(function(x) return sm.nn.softmax(x, 1) end)
    check.gradient(captured, { input:transpose(1, 2) })

    local tracked = tensor({ 0, 0 }, nil, true)
    local probabilities, count = check.allocations(sm.nn.softmax, tracked)
    assert(probabilities:requires_grad() and count == (device == "cuda" and 1 or 5))
    local untracked, inference_count = check.allocations(function() return sm.no_grad(sm.nn.softmax, tracked) end)
    assert(not untracked:requires_grad() and inference_count == 1)
    sm.no_grad(function() probabilities:set_(9, 1) end)
    local objective = (probabilities * tensor({ 2, 4 })):sum()
    objective:backward()
    check.tensor(tracked.grad, { 2 }, { -0.5, 0.5 })

    if device == "cuda" then
        local log_input, log_allocations = check.allocations(function()
            return sm.no_grad(sm.nn.log_softmax, tensor({ 1, 2, 3, -1, 0, 2 }, { 2, 3 }))
        end)
        assert(log_allocations == 1, "CUDA log_softmax forward should allocate only its result")
        assert(log_input:isfinite():all():get(), "CUDA log_softmax produced non-finite values")
        for _, width in ipairs({ 33, 128, 129, 256, 257 }) do row_gradient(width) end
        local mutated = tensor({ 1, 2 }, nil, true)
        local before = sm.nn.softmax(mutated)
        sm.no_grad(function() mutated:set_(9, 1) end)
        check.fails("saved input 1 was modified in place", function() before:sum():backward() end)

        local masked = tensor({ 0, -inf, -inf, -inf }, { 2, 2 }, true)
        sm.nn.softmax(masked):sum():backward()
        assert(masked.grad:get(1, 1) == 0 and masked.grad:get(1, 2) == 0)
        for col = 1, 2 do
            local value = masked.grad:get(2, col)
            assert(value ~= value, "softmax gradient should propagate an all-masked row's NaNs")
        end
    end
    print("PASS " .. device .. " softmax and log_softmax forward, gradients, and capture")
end
