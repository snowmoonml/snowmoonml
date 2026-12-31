-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local dtype = require("snowmoon.core.dtype")

local function check_cublas(tensor)
    local compiler = require("snowmoon.backend.cuda.compiler")
    local identity, values = {}, {}
    for index = 1, 256 do
        identity[index] = (index - 1) % 17 == 0 and 1 or 0
        values[index] = index
    end
    local a, b = tensor(identity, { 16, 16 }), tensor(values, { 16, 16 })
    local launch, fallback = compiler.launch, false
    compiler.launch = function(name, ...)
        fallback = fallback or name == "sm_matmul_kernel"
        return launch(name, ...)
    end
    local ok, result = pcall(sm.matmul, a, b)
    compiler.launch = launch
    assert(ok, result)
    local capability = require("snowmoon.backend.cuda.runtime").load().capability
    assert(fallback == (capability < 80), "aligned bfloat16 matmul took an unexpected backend path")
    check.tensor(result:to("cpu"), { 16, 16 }, values)
end

return function(device)
    local function tensor(values, shape, tracked)
        return sm.tensor(values, shape, { device = device, dtype = "bfloat16", requires_grad = tracked })
    end

    assert(dtype.resolve("bfloat16").bytes == 2)
    local a = tensor({ 1, 2, 3, 4 }, { 2, 2 }, true)
    local b = tensor({ 2, 0, 1, 2 }, { 2, 2 }, true)
    local result = a:matmul(b)
    assert(result:dtype() == "float32")
    check.tensor(result, { 2, 2 }, { 4, 4, 10, 8 })
    result:sum():backward()
    assert(a.grad:dtype() == "float32" and b.grad:dtype() == "float32")
    check.tensor(a.grad, { 2, 2 }, { 2, 3, 2, 3 })
    check.tensor(b.grad, { 2, 2 }, { 4, 4, 6, 6 })

    local noncontiguous = tensor({ 9, 1, 0, 2, 0, 3, 0, 4, 0 }):slice(1, 2, 9):reshape({ 2, 4 })
        :slice(2, 1, 3, 2)
    check.tensor(noncontiguous:matmul(b:transpose(1, 2)), { 2, 2 }, { 2, 5, 6, 11 })
    local odd_offset = tensor({ 9, 1, 2, 3, 4 }):slice(1, 2, 5):reshape({ 2, 2 })
    check.tensor(odd_offset:matmul(b), { 2, 2 }, { 4, 4, 10, 8 })
    check.tensor(tensor({ 1, 2 }):matmul(tensor({ 2, 4 })), {}, { 10 })
    check.tensor(tensor({}, { 2, 0 }):matmul(tensor({}, { 0, 2 })), { 2, 2 }, { 0, 0, 0, 0 })
    local host = noncontiguous:to("cpu")
    assert(host:dtype() == "bfloat16" and host:device() == "cpu")
    check.tensor(host:to(device), { 2, 2 }, { 1, 2, 3, 4 })
    if device == "cuda" then
        check.tensor(host:transpose(1, 2):to("cuda"), { 2, 2 }, { 1, 3, 2, 4 })
        check_cublas(tensor)
    end

    local leaf = tensor({ 1, 2, 3, 4 }, { 2, 2 }, true)
    local seed = sm.tensor({ 3 }, nil, { device = device })
    leaf:select(1, 2):slice(1, 1, 1):backward(seed)
    check.tensor(leaf.grad, { 2, 2 }, { 0, 0, 3, 0 })
    local vector = tensor({ 1, 2 }):requires_grad_()
    vector:expand({ 2, 2 }):to(device):cast("float32"):sum():backward()
    check.tensor(vector.grad, { 2 }, { 2, 2 })
    if device == "cuda" then
        vector:zero_grad()
        vector:to("cpu"):cast("float32"):sum():backward()
        assert(vector.grad:device() == "cuda" and vector.grad:dtype() == "float32")
        check.tensor(vector.grad, { 2 }, { 1, 1 })
    end

    local compiled = sm.jit(function(x, weights)
        return x:cast("bfloat16"):matmul(weights:cast("bfloat16")):sum()
    end)
    local master = b:cast("float32")
    local features = a:cast("float32")
    local dw = sm.grad(function(weights) return compiled(features, weights) end)(master)
    check.tensor(dw, { 2, 2 }, { 4, 4, 6, 6 })
    local step = 0.03125
    local high = sm.tensor({ 2 + step, 0, 1, 2 }, { 2, 2 }, { device = device })
    local low = sm.tensor({ 2 - step, 0, 1, 2 }, { 2, 2 }, { device = device })
    assert((compiled(features, high):get() - compiled(features, low):get()) / (2 * step) == dw:get(1, 1))

    local weight = sm.tensor({ 1, 1 }, { 2, 1 }, { device = device, requires_grad = true })
    local optimizer = sm.optim.SGD({ weight }, { lr = 0.125 })
    compiled(features, weight):backward()
    optimizer:step()
    check.tensor(weight, { 2, 1 }, { 0.5, 0.25 })

    check.fails("requires float32", function() return tensor({ 1 }) + 1 end)
    check.fails("dtypes must match", function() return a:matmul(master) end)
    check.fails("optimizer parameters must be float32", function() sm.optim.SGD({ a }) end)

    local stale = a:matmul(b):sum()
    sm.no_grad(function() b:set_(1, 1, 1) end)
    check.fails("saved input 2 was modified in place", function() stale:backward() end)
    print("PASS " .. device .. " bfloat16 storage, matmul, transfers, and float32 gradients")
end
