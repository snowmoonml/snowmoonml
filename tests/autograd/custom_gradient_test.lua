-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local tape = require("snowmoon.autograd.tape")
local check = require("tests.check")

local device = arg[1] or "cpu"
if device == "cuda" then assert(sm.cuda.is_available(), "CUDA is required for the CUDA custom gradient tests") end

local function tensor(values, shape, tracked, dtype)
    return sm.tensor(values, shape, { device = device, requires_grad = tracked, dtype = dtype })
end

local function scalar(value, tracked)
    return tensor({ value }, {}, tracked)
end

local a, b = scalar(2, true), scalar(3, true)
local product = sm.custom_gradient(function(x, y, scale, optional)
    assert(optional == nil)
    local output = x * y
    assert(not output:requires_grad())
    return output, { x = x, y = y, scale = scale }
end, function(saved, dy)
    local weighted = dy * saved.scale
    return weighted * saved.y, weighted * saved.x, nil, nil
end)

local result = product(a, b, 2, nil)
assert(result:get() == 6 and result:requires_grad())
result:backward()
assert(a.grad:get() == 6 and b.grad:get() == 4)
local da, db = sm.grad(function(x, y) return product(x, y, 2, nil) end)(a, b)
assert(da:get() == 6 and db:get() == 4)
a:zero_grad()
product(a, a, 3, nil):backward()
assert(a.grad:get() == 12)
assert(not sm.no_grad(product, a, b, 2, nil):requires_grad())

local cubic = sm.custom_gradient(function(x) return x * x * x, { squared = x * x } end,
    function(saved, dy) return 3 * saved.squared * dy end)
check.gradient(cubic, { tensor({ -2, 0, 1.5 }, { 3 }) })

local skipped = sm.custom_gradient(function(x) return x * 2 end, function() return nil end)
local zero = sm.custom_gradient(function(x) return x * 2 end, function(_, dy) return dy * 0 end)
a:zero_grad()
skipped(a):backward()
assert(a.grad == nil)
assert(sm.grad(function(x) return skipped(x) + 5 * x end)(a):get() == 5)
zero(a):backward()
assert(a.grad and a.grad:get() == 0)

local original = { scale = 2 }
local save_snapshot = sm.custom_gradient(function(x) return x + 1, original end,
    function(saved, dy)
        local partial = saved.scale * dy
        saved.scale = 77
        return partial
    end)
a:zero_grad()
local snapshot = save_snapshot(a)
original.scale = 99
snapshot:backward(nil, { retain_graph = true })
snapshot:backward()
assert(a.grad:get() == 4)

local tracked = tensor({ 2, 3 }, { 1, 2 }, true)
local external = tensor({ 3, 4 }, { 1, 2 })
local use_saved_view = sm.custom_gradient(function(x, coefficients)
    return x * coefficients, { coefficients = coefficients:transpose(1, 2) }
end, function(saved, dy)
    return dy * saved.coefficients:transpose(1, 2), nil
end)
local stale = use_saved_view(tracked, external):sum()
external:set_(9, 1, 1)
check.fails("custom_gradient saved value coefficients was modified in place", function() stale:backward() end)
assert(tracked.grad == nil)

local save_output = sm.custom_gradient(function(x)
    local out = x * 3
    return out, { out = out }
end, function(saved, dy) return saved.out * dy end)
local output = save_output(tracked)
local output_loss = output:sum()
sm.no_grad(function() output:transpose(1, 2):set_(50, 1, 1) end)
check.fails("saved value out was modified in place", function() output_loss:backward() end)

local function passthrough(_, dy) return dy end
local alias = sm.custom_gradient(function(x) return x:transpose(1, 2) end, passthrough)
check.fails("must not alias an input", function() alias(tracked) end)
local mutate = sm.custom_gradient(function(x)
    sm.no_grad(function() x:transpose(1, 2):set_(9, 1, 1) end)
    return x * 2
end, passthrough)
check.fails("cannot modify", function() mutate(tracked) end)
assert(tracked:get(1, 1) == 2 and tracked:version() == 0)

local mutate_gradient = sm.custom_gradient(function(x) return x * 2 end, function(_, dy)
    return dy:add_(1)
end)
check.fails("cannot modify", function() mutate_gradient(a):backward() end)
local mutate_saved = sm.custom_gradient(function(x) return 2 * x, { x = x } end,
    function(saved, dy)
        saved.x:set_(100)
        return dy
    end)
check.fails("cannot modify", function() mutate_saved(a):backward() end)
assert(a:get() == 2)

local parameter = scalar(2, true)
local objective = parameter * 2
objective:backward()
local optimizer = sm.optim.AdamW({ parameter })
local update_in_forward = sm.custom_gradient(function(x)
    optimizer:step()
    return x * 2
end, passthrough)
check.fails("cannot modify", function() update_in_forward(parameter) end)
assert(parameter:get() == 2 and parameter:version() == 0)

local short = sm.custom_gradient(function(x) return 2 * x end, passthrough)
check.fails("one result per forward argument", function() short(a, nil):backward() end)
local excess = sm.custom_gradient(function(x) return 2 * x end, function(_, dy) return dy, nil end)
check.fails("one result per forward argument", function() excess(a):backward() end)
local bad_shape = sm.custom_gradient(function(x) return 2 * x end, function(_, dy) return dy:reshape({ 1 }) end)
check.fails("must match the input shape", function() bad_shape(a):backward() end)
local bad_dtype = sm.custom_gradient(function(x) return 2 * x end, function(_, dy) return dy:cast("bfloat16") end)
check.fails("must be float32 on the input device", function() bad_dtype(a):backward() end)
local bad_scalar = sm.custom_gradient(function(x) return 2 * x end, function(_, dy) return dy, dy end)
check.fails("must be nil for a nondifferentiable input", function() bad_scalar(a, 1):backward() end)
local nested = sm.custom_gradient(function(x) return 2 * x, { pair = { x } } end, passthrough)
check.fails("flat table", function() nested(a) end)
check.fails("unavailable inside sm.jit", function() sm.jit(cubic)(a) end)

local saved = setmetatable({}, { __mode = "k" })
local transient = sm.custom_gradient(function(x)
    local temporary = x * 2
    saved[temporary] = true
    return x * x, { temporary = temporary }
end, function(values, dy) return dy * values.temporary end)
tape.single_use({ a }, function()
    local loss = transient(a)
    collectgarbage("collect")
    assert(next(saved) ~= nil)
    loss:backward()
    collectgarbage("collect")
    assert(next(saved) == nil, "single-use backward retained custom saved values")
end)

do
    local point = tensor({ 1, 2, 3 }, { 3 })
    local direction = tensor({ 4, 5, 6 }, { 3 })
    local square = sm.custom_gradient(function(x)
        return x * x, { input = x }
    end, function(saved, dy)
        return 2 * saved.input * dy
    end, function(saved, _, tangent)
        return 2 * saved.input * tangent
    end)
    local value, tangent = sm.jvp(square, { point }, { direction })
    check.tensor(value, { 3 }, { 1, 4, 9 })
    check.tensor(tangent, { 3 }, { 8, 20, 36 })
    local no_grad_value, no_grad_tangent = sm.no_grad(sm.jvp, square, { point }, { direction })
    check.tensor(no_grad_value, { 3 }, { 1, 4, 9 })
    check.tensor(no_grad_tangent, { 3 }, { 8, 20, 36 })

    local scaled = sm.custom_gradient(function(x, scale)
        return x * scale, { input = x, scale = scale }
    end, function(saved, dy)
        return dy * saved.scale, nil
    end, function(saved, _, input_tangent, scale_tangent)
        assert(scale_tangent == nil, "scalar argument must have no tangent")
        return input_tangent * saved.scale
    end)
    local scaled_value, scaled_tangent = sm.jvp(function(x)
        return scaled(x, 4)
    end, { point }, { direction })
    check.tensor(scaled_value, { 3 }, { 4, 8, 12 })
    check.tensor(scaled_tangent, { 3 }, { 16, 20, 24 })

    local bad_shape = sm.custom_gradient(function(x) return x * x end, function(_, dy) return dy end,
        function(_, _, tangent) return tangent:slice(1, 1, 1) end)
    check.fails("jvp for custom_gradient requires matching primal and tangent shapes", function()
        sm.jvp(bad_shape, { point }, { direction })
    end)
    local mutate_tangent = sm.custom_gradient(function(x) return x * x end, function(_, dy) return dy end,
        function(_, _, tangent)
            tangent:set_(99, 1)
            return tangent
        end)
    local tangent_before = direction:get(1)
    check.fails("cannot modify", function() sm.jvp(mutate_tangent, { point }, { direction }) end)
    assert(direction:get(1) == tangent_before, "failed custom_gradient jvp modified the tangent input")
    local exposed_saved
    local saved_isolated = sm.custom_gradient(function(x)
        local saved = { input = x, scale = 2 }
        exposed_saved = saved
        return x * x, saved
    end, function(saved, dy)
        return 2 * saved.scale * saved.input * dy
    end, function(saved, _, tangent)
        local scale = saved.scale
        saved.scale = 999
        return 2 * scale * saved.input * tangent
    end)
    local isolated_value, isolated_tangent = sm.jvp(saved_isolated, { point }, { direction })
    check.tensor(isolated_value, { 3 }, { 1, 4, 9 })
    check.tensor(isolated_tangent, { 3 }, { 16, 40, 72 })
    assert(exposed_saved.scale == 2, "custom_gradient jvp mutated the saved table keys")
    local isolated_grad = sm.grad(function(x)
        return (saved_isolated(x) * direction):sum()
    end)(point)
    check.tensor(isolated_grad, { 3 }, { 16, 40, 72 })
    local tangent_grad = sm.grad(function(z)
        local _, tangent = sm.jvp(square, { z }, { direction })
        return tangent:sum()
    end)(point)
    check.tensor(tangent_grad, { 3 }, { 8, 10, 12 })
    local function scalar_square(z)
        return (square(z) * direction):sum()
    end
    local reverse_gradient, reverse_hvp = sm.jvp(sm.grad(scalar_square), { point }, { direction })
    check.tensor(reverse_gradient, { 3 }, { 2 * point:get(1) * direction:get(1),
        2 * point:get(2) * direction:get(2), 2 * point:get(3) * direction:get(3) })
    check.tensor(reverse_hvp, { 3 }, { 2 * direction:get(1) * direction:get(1),
        2 * direction:get(2) * direction:get(2), 2 * direction:get(3) * direction:get(3) })
    local nested_reverse = sm.grad(function(z)
        local gradient = sm.grad(scalar_square)(z)
        return (gradient * direction):sum()
    end)(point)
    check.tensor(nested_reverse, { 3 }, { 2 * direction:get(1) * direction:get(1),
        2 * direction:get(2) * direction:get(2), 2 * direction:get(3) * direction:get(3) })
    local mutate_saved = sm.custom_gradient(function(x)
        return x * x, { input = x }
    end, function(saved, dy)
        return 2 * saved.input * dy
    end, function(saved, _, tangent)
        saved.input:set_(5, 1)
        return tangent
    end)
    check.fails("cannot modify", function() sm.jvp(mutate_saved, { point }, { direction }) end)
    assert(point:get(1) == 1, "failed jvp rule modified its input")
end

print("PASS " .. device .. " custom gradients, saved values, nil slots, forward-mode, and mutation guards")
