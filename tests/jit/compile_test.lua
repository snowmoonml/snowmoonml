-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    local function tensor(values, shape)
        return sm.tensor(values, shape, { device = device })
    end

    local captures = 0
    local function objective(a, b)
        return (sm.mul(a, b) + a):sum()
    end
    local compiled = sm.jit(function(a, b)
        captures = captures + 1
        return objective(a, b)
    end)
    local a, b = tensor({ 1, 2, 3 }):requires_grad_(), tensor({ 2, 4, 5 }):requires_grad_()
    local result = compiled(a, b)
    assert(result:get() == objective(a, b):get())
    assert(compiled(b, a):get() == objective(b, a):get() and captures == 1)
    result:backward()
    check.tensor(a.grad, { 3 }, { 3, 5, 6 })
    check.tensor(b.grad, { 3 }, { 1, 2, 3 })
    local da, db = sm.grad(compiled)(a, b)
    check.tensor(da, { 3 }, { 3, 5, 6 })
    check.tensor(db, { 3 }, { 1, 2, 3 })
    assert(not sm.no_grad(compiled, a, b):requires_grad() and captures == 1)
    check.gradient(compiled, { tensor({ 3, -4, 5 }), tensor({ 1, 2, -3 }) })
    assert(captures == 1)

    local reshaped = sm.jit(function(x)
        local shape = x:shape()
        local copy = x:reshape(shape)
        shape[1] = 99
        return copy:sum(nil, true), copy
    end)
    local matrix = tensor({ 1, 2, 3, 4 }, { 2, 2 })
    for _ = 1, 2 do
        local sum, view = reshaped(matrix)
        check.tensor(sum, { 1, 1 }, { 10 })
        check.tensor(view, { 2, 2 }, { 1, 2, 3, 4 })
        view:set_(1, 1, 1)
    end
    assert(matrix:version() == 2)

    local specialize = sm.jit(function(x, y)
        local stride = x:strides()[1]
        return (x == y and -x or x) + stride
    end)
    check.tensor(specialize(matrix, matrix), { 2, 2 }, { 1, 0, -1, -2 })
    check.tensor(specialize(matrix, matrix:transpose(1, 2)), { 2, 2 }, { 3, 4, 5, 6 })
    local transpose = matrix:transpose(1, 2)
    check.tensor(specialize(transpose, transpose), { 2, 2 }, { 0, -2, -1, -3 })
    local offset = sm.jit(function(x) return x:slice(1, 1, 1) * 2 end)
    check.tensor(offset(matrix:select(1, 1)), { 1 }, { 2 })
    check.tensor(offset(matrix:select(1, 2)), { 1 }, { 6 })

    local scalar = tensor({ 3 }, {})
    assert(sm.jit(function(x) return -x ^ 2 end)(scalar):get() == -9)
    local softmax = sm.jit(sm.nn.softmax)
    assert(math.abs(softmax(matrix):sum():get() - 2) < 1e-6)
    local transfer = sm.jit(function(x) return x:to("cpu") end)
    local x = tensor({ 2 }):requires_grad_()
    local host = transfer(x)
    assert(host:device() == "cpu" and host:get(1) == 2)
    host:sum():backward()
    assert(x.grad:device() == device and x.grad:get(1) == 1)

    local constant = tensor({ 3 })
    local product = compiled(x, constant)
    constant:set_(9, 1)
    check.fails("saved input 2 was modified in place", function() product:backward() end)
    check.fails("pass external tensors", function() sm.jit(function(y) return y + constant end)(x) end)
    check.fails("reading tensor values", function() sm.jit(function(y) return y:get(1) end)(x) end)
    check.fails("reading tensor values", function() sm.jit(function(y) return y + constant:get(1) end)(x) end)
    check.fails("in-place", function() sm.jit(function(y) return y:add_(1) end)(x) end)
    check.fails("in-place", function()
        sm.jit(function(y)
            constant:set_(0, 1)
            return y
        end)(x)
    end)
    check.fails("in-place", function()
        sm.jit(function(y)
            y.grad = y
            return y
        end)(x)
    end)
    check.fails("reading gradients", function() sm.jit(function(y) return y.grad end)(x) end)
    local optimizer = sm.optim.SGD({ x })
    local grad_before = x.grad
    check.fails("clearing gradients", function()
        sm.jit(function(y)
            optimizer:zero_grad()
            return y * 2
        end)(x)
    end)
    assert(x.grad == grad_before, "capture cleared a live optimizer gradient")
    check.fails("tensor construction", function() sm.jit(function() return tensor({ 2 }) end)(x) end)
    check.fails("captured tensors", function() sm.jit(function(y) return y, 2 end)(x) end)
    check.fails("tensor arguments", function() compiled(a, nil, b) end)
    check.fails("cannot yield", function() sm.jit(function(y) return coroutine.yield(y) end)(x) end)
    assert(constant:get(1) == 9)

    local first = true
    local retry = sm.jit(function(y)
        local result = y * 2
        if first then error("interrupted capture") end
        return result
    end)
    check.fails("interrupted capture", function() retry(x) end)
    first = false
    assert(retry(x):get(1) == 4)

    local cached = 0
    local identity = sm.jit(function(input)
        cached = cached + 1
        return input
    end)
    for size = 1, 17 do
        local input = tensor({}, { size, 0 })
        assert(identity(input) == input)
    end
    identity(tensor({}, { 1, 0 }))
    assert(cached == 18 and (x * 2):get(1) == 4)
    do
        local loop = sm.jit(function(value)
            local total = value * 0
            for index = 1, 3 do total = total + value * (index + 0.5) end
            return total
        end)
        local loop_input = tensor({ 1, 2, 3 }):requires_grad_()
        local looped = loop(loop_input)
        check.tensor(looped, { 3 }, { 7.5, 15, 22.5 })
        looped:sum():backward()
        check.tensor(loop_input.grad, { 3 }, { 7.5, 7.5, 7.5 })

        local branch = sm.jit(function(value)
            if value:shape()[1] > 2 then return value * 2 end
            return value * 3
        end)
        local short = tensor({ 1, 2 }):requires_grad_()
        local long = tensor({ 1, 2, 3 }):requires_grad_()
        check.tensor(branch(short), { 2 }, { 3, 6 })
        local doubled = branch(long)
        check.tensor(doubled, { 3 }, { 2, 4, 6 })
        doubled:sum():backward()
        check.tensor(long.grad, { 3 }, { 2, 2, 2 })
        check.tensor(sm.grad(function(value) return branch(value):sum() end)(long), { 3 }, { 2, 2, 2 })

        local multi = sm.jit(function(left, right)
            local product = left * right
            return product:sum(), product
        end)
        local left = tensor({ 2, 3 }):requires_grad_()
        local right = tensor({ 4, 5 }):requires_grad_()
        local total, product = multi(left, right)
        assert(total:get() == 23)
        check.tensor(product, { 2 }, { 8, 15 })
        local left_grad, right_grad = sm.grad(function(a, b)
            local scalar, values = multi(a, b)
            return scalar + (values * values):sum()
        end)(left, right)
        check.tensor(left_grad, { 2 }, { 4 * 17, 5 * 31 })
        check.tensor(right_grad, { 2 }, { 2 * 17, 3 * 31 })
    end
    print("PASS " .. device .. " jit capture, replay, specialization, and gradients")
end
