-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local placement = { device = device }
local strict = sm.cuda.deterministic

assert(not sm.cuda.is_deterministic())
local a, b, c = strict(function(first, last)
    assert(sm.cuda.is_deterministic())
    assert(not coroutine.wrap(sm.cuda.is_deterministic)())
    return sm.matmul_precision("float32", function()
        assert(sm.cuda.is_deterministic())
        return strict(function() return first, nil, last end)
    end)
end, 1, 3)
assert(a == 1 and b == nil and c == 3 and not sm.cuda.is_deterministic())
check.fails("scope failure", function() strict(function() error("scope failure") end) end)
assert(not sm.cuda.is_deterministic())

local values, labels = {}, {}
for item = 1, 8192 do
    local pair = { 2^28, 1, -(2^28), 3 }
    values[#values + 1], values[#values + 2] = pair[(item - 1) % 4 + 1], 0.125
    labels[#labels + 1], labels[#labels + 2] = item % 4 == 0 and 2 or 1, 3
end
local input = sm.tensor(values, { 8192, 2 }, placement):transpose(1, 2)
local ids = sm.indices(labels, { 8192, 2 }, { device = device, dtype = "int32" }):transpose(1, 2)
local base = sm.tensor({ 7, 2, 1, 0, 11, 4, 0, -0.0 }, { 2, 4 }, placement)
local expected = sm.scatter_add(base:to("cpu"), 2, ids:to("cpu"), input:to("cpu")):to_table({ flat = true })
local compiled = sm.jit(function(x, i, v) return sm.scatter_add(x, 2, i, v) end)
compiled(base, ids, input)
strict(function()
    for _ = 1, 3 do
        local result = compiled(base, ids, input)
        check.tensor(result, { 2, 4 }, expected)
        assert(1 / result:get(2, 4) == -math.huge, "untouched negative zero changed sign")
    end
    local high_rank = { 1, 1, 1, 1, 1, 1, 1, 2, 8192 }
    local high_base = { 1, 1, 1, 1, 1, 1, 1, 2, 4 }
    local result = sm.scatter_add(base:reshape(high_base), 9, ids:to(device):reshape(high_rank),
        input:to(device):reshape(high_rank))
    check.tensor(result:reshape({ 2, 4 }), { 2, 4 }, expected)
    check.fails("out of bounds", function()
        sm.scatter_add(base, 2, sm.indices({ 1, 7 }, { 2, 1 }, placement), sm.ones({ 2, 1 }, placement))
    end)
end)

local zero = sm.zeros({ 2, 4 }, { device = device, requires_grad = true })
local expected_grad = sm.scatter_add(zero:detach():to("cpu"), 2, ids:to("cpu"), input:to("cpu")):to_table({ flat = true })
local function gather(x, i)
    return sm.gather(x, 2, i)
end
strict(function() gather(zero, ids):backward(input) end)
check.tensor(zero.grad, { 2, 4 }, expected_grad)
zero:zero_grad()
local replay = strict(sm.remat(gather), zero, ids)
replay:backward(input)
check.tensor(zero.grad, { 2, 4 }, expected_grad)

local custom = sm.register_op("test::unverified", {
    forward = { cpu = function(_, x) return x + 1 end, cuda = function(_, x) return x + 1 end },
    backward = function(_, g) return g end,
})
local gradient = sm.custom_gradient(function(x) return x + 1 end, function(_, g) return g end)
if device == "cuda" then
    check.fails("test::unverified has no verified deterministic implementation on cuda",
        function() strict(custom, zero) end)
    check.fails("custom_gradient has no verified deterministic implementation on cuda",
        function() strict(gradient, zero) end)
    local saved = custom(zero):sum()
    check.fails("test::unverified backward has no verified deterministic implementation on cuda",
        function() strict(saved.backward, saved) end)
else
    assert(strict(custom, zero):sum():get() == 8)
end

print("PASS " .. device .. " strict scope, ordered scatter and gather gradients, cached JIT, remat, and custom callback policy")
