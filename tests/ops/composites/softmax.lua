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

return function(device)
    local function tensor(values, shape, tracked)
        return sm.tensor(values, shape, { device = device, requires_grad = tracked })
    end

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
    local captured = sm.jit(function(x) return sm.nn.softmax(x, 1) end)
    check.gradient(captured, { input:transpose(1, 2) })

    local tracked = tensor({ 0, 0 }, nil, true)
    local probabilities, count = check.allocations(sm.nn.softmax, tracked)
    assert(probabilities:requires_grad() and count == 5)
    local untracked, inference_count = check.allocations(function() return sm.no_grad(sm.nn.softmax, tracked) end)
    assert(not untracked:requires_grad() and inference_count == 1)
    sm.no_grad(function() probabilities:set_(9, 1) end)
    local objective = (probabilities * tensor({ 2, 4 })):sum()
    objective:backward()
    check.tensor(tracked.grad, { 2 }, { -0.5, 0.5 })
    print("PASS " .. device .. " fused softmax, float32 parity, and tracked replay")
end
