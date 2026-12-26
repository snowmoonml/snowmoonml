-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local device = arg[1] or "cpu"
local grad = sm.grad

local function tensor(values, shape) return sm.tensor(values, shape, { device = device }) end
local function scalar(value) return tensor({ value }, {}) end
local function close(actual, expected)
    assert(math.abs(actual - expected) <= 2e-6, ("expected %.8g, got %.8g"):format(expected, actual))
end

local function cubic(x) return x * x * x end
local first = grad(cubic)
local second = grad(first)
local third = grad(second)
local x = scalar(2):requires_grad_()
assert(first(x):get() == 12 and second(x):get() == 12 and third(x):get() == 6 and grad(third)(x):get() == 0)
assert(x.grad == nil and not second(x):requires_grad())
assert(grad(grad(function(a) return a * 4 end))(x):get() == 0)

local mixed = grad(function(a, b)
    local _, derivatives = sm.value_and_grad(function(inner) return b * (inner * inner + inner) end)(a)
    return derivatives[1]
end)
local da, db = mixed(x, scalar(3))
assert(da:get() == 6 and db:get() == 5)
local value_path = grad(function(a) return (sm.value_and_grad(cubic)(a)) end)
assert(value_path(x):get() == first(x):get())
local function product(a, b) return a * b end
assert(grad(function(a) return (grad(product)(a, a)) end)(x):get() == 1)
assert(grad(function(a) return sm.no_grad(first, a) * a end)(x):get() == 12)

local function sigmoid(a) return a:sigmoid() end
close(grad(grad(grad(sigmoid)))(scalar(0)):get(), -0.125)
close(grad(grad(sm.nn.silu))(scalar(0)):get(), 0.5)
close(grad(grad(function(a) return sm.nn.gelu(a, "none") end))(scalar(0)):get(), math.sqrt(2 / math.pi))
local compiled = grad(grad(sm.jit(function(a) return cubic(a) + a end)))
assert(compiled(x):get() == 12)
local outer_only = sm.jit(function(a) return a * a + a end)
local function differentiated_constant(a)
    return (grad(function(b) return b * outer_only(a) end)(scalar(3)))
end
assert(grad(differentiated_constant)(x):get() == 5)

local function hvp(fn, point, direction)
    local derivative = grad(fn)
    return grad(function(a) return (derivative(a) * direction):sum() end)(point)
end

local matrix = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
local direction = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
local strided = hvp(function(a)
    local view = a:slice(2, 1, 3, 2):select(1, 2)
    return (view * view):sum()
end, matrix, direction)
check.tensor(strided, { 2, 3 }, { 0, 0, 0, 8, 0, 12 })

local ids = sm.indices({ 2, 2, 4 }, nil, { device = device })
local gathered = hvp(function(a)
    local values = sm.gather(a, 1, ids)
    return (values * values):sum()
end, tensor({ 0.2, 0.3, 0.4, 0.5 }), tensor({ 1, 2, 3, 4 }))
check.tensor(gathered, { 4 }, { 0, 8, 0, 8 })

local labels = sm.indices({ 2 }, nil, { device = device })
local logits, v = { 1, 2, 3 }, { 0.2, -0.4, 0.7 }
local curvature = hvp(function(a) return sm.nn.cross_entropy(a, labels) end,
    tensor(logits, { 1, 3 }), tensor(v, { 1, 3 }))
local mass, weighted = 0, 0
for i = 1, #logits do
    mass = mass + math.exp(logits[i])
    weighted = weighted + math.exp(logits[i]) * v[i]
end
for i = 1, #logits do close(curvature:get(1, i), math.exp(logits[i]) / mass * (v[i] - weighted / mass)) end

local opaque = sm.custom_gradient(function(a) return a * a, { input = a } end,
    function(saved, g) return 2 * g * saved.input end)
assert(grad(opaque)(x):get() == 4)
close(grad(grad(opaque))(x):get(), 2)
local function mutate(a)
    local saved = a * a
    sm.no_grad(function() a:add_(1) end)
    return saved
end
check.fails("saved input 1 was modified in place", function() grad(grad(mutate))(scalar(2)) end)
assert(second(x):get() == 12 and x.grad == nil)

-- Second-order derivatives through var/std backward rules (axis, multiple axes,
-- keepdim, correction) compared with numerical directional derivatives.
do
    local function double(values, shape)
        return sm.tensor(values, shape, { device = device, dtype = "float64" })
    end
    local point = double({ 1.2, -0.7, 2.5, 0.3 }, { 2, 2 })
    local direction2 = double({ 0.2, -0.5, 0.7, 1.1 }, { 2, 2 })
    local function check_hvp(label, objective)
        local first = sm.grad(objective)
        local analytic = sm.grad(function(value)
            return (first(value) * direction2):sum()
        end)(point)
        local step = 1e-5
        local numeric = (first(point + step * direction2) - first(point - step * direction2)) / (2 * step)
        assert((analytic - numeric):abs():max():get() < 1e-7,
            label .. " second-order var/std mismatch")
        local _, mixed = sm.jvp(first, { point }, { direction2 })
        assert((mixed - analytic):abs():max():get() < 1e-7,
            label .. " mixed forward-over-reverse var/std mismatch")
    end
    check_hvp("var", function(value) return value:var() end)
    check_hvp("std", function(value) return value:std() end)
    check_hvp("var_axis", function(value) return value:var(2, true):sum() end)
    check_hvp("std_axis", function(value) return value:std(2):sum() end)
    check_hvp("var_axes", function(value) return value:var({ 1, 2 }):sum() end)
    check_hvp("std_axes", function(value) return value:std({ 1, 2 }):sum() end)
    local constant = double({ 2, 2, 2, 2 }, { 2, 2 })
    local first_std = sm.grad(function(value) return value:std() end)
    local zero_second = sm.grad(function(value)
        return (first_std(value) * direction2):sum()
    end)(constant)
    assert((zero_second):abs():max():get() == 0, "std second derivative at zero variance must be zero")
end

-- Higher-order gradients through embedding lookup (its transpose operator is
-- the differentiable adjoint, including zero-padding index 0).
do
    local op = require("snowmoon.ops.registry").call
    local ids = sm.indices({ 2, 1, 2 }, { 3 }, { device = device, dtype = "int64" })
    local weights = tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 2 }):requires_grad_()
    local coefficients = tensor({ 0.5, -1, 2, 1.5, -0.5, 0.25 }, { 3, 2 }):requires_grad_()
    local probe = tensor({ 0.5, -1, 2, 1.5, -0.5, 0.25 }, { 3, 2 })
    local function lookup(w, index)
        return op("embedding_lookup", w, index)
    end
    local mixed = grad(function(c)
        local dw = grad(function(w)
            return (lookup(w, ids) * c):sum()
        end)(weights)
        return (dw * probe):sum()
    end)(coefficients)
    check.tensor(mixed, { 3, 2 }, { 2, 1.5, 0.5, -1, 2, 1.5 })
    local second = grad(function(w)
        local first = grad(function(z) return lookup(z, ids):sum() end)(w)
        return first:sum()
    end)(weights)
    check.tensor(second, { 3, 2 }, { 0, 0, 0, 0, 0, 0 })
    local padded_ids = sm.indices({ 0, 2, 0, 1, 2 }, { 5 }, { device = device, dtype = "int64" })
    local padded_coefficients = tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }, { 5, 2 }):requires_grad_()
    local padded_mixed = grad(function(c)
        local dw = grad(function(w)
            return (op("embedding_lookup", w, padded_ids, true) * c):sum()
        end)(weights)
        return (dw * probe):sum()
    end)(padded_coefficients)
    check.tensor(padded_mixed, { 5, 2 }, { 0, 0, 2, 1.5, 0, 0, 0.5, -1, 2, 1.5 })
    local _, lookup_direction = sm.jvp(function(w)
        return lookup(w, ids)
    end, { weights }, { tensor({ 1, 1, 1, 1, 1, 1 }, { 3, 2 }) })
    check.tensor(lookup_direction, { 3, 2 }, { 1, 1, 1, 1, 1, 1 })
end

-- Higher-order gradients through scatter (overwrite) and gather adjoints.
do
    local base = tensor({ 1, 2, 3 }, { 3 })
    local indices = sm.indices({ 3, 1 }, { 2 }, { device = device, dtype = "int64" })
    local updates = tensor({ 4, 5 }, { 2 }):requires_grad_()
    local upstream = tensor({ 10, 20, 30 }, { 3 }):requires_grad_()
    local probe = tensor({ 1, 2 }, { 2 })
    local mixed = grad(function(c)
        local du = grad(function(u)
            return (sm.scatter(base, 1, indices, u) * c):sum()
        end)(updates)
        return (du * probe):sum()
    end)(upstream)
    check.tensor(mixed, { 3 }, { 2, 0, 1 })
    local scattered_base = tensor({ 10, 20, 30 }, { 3 }):requires_grad_()
    local probe_full = tensor({ 1, 2, 3 }, { 3 })
    local mixed_input = grad(function(c)
        local dx = grad(function(x)
            return (sm.scatter(x, 1, indices, updates) * c):sum()
        end)(scattered_base)
        return (dx * probe_full):sum()
    end)(upstream)
    check.tensor(mixed_input, { 3 }, { 0, 2, 0 })
end

-- Higher-order coverage for newer bilinear, fold, and padding paths.
do
    local function double(values, shape)
        return sm.tensor(values, shape, { device = device, dtype = "float32" })
    end
    local function check_hvp(label, fn, point, direction)
        local first = sm.grad(fn)
        local nested = sm.grad(function(value)
            return (first(value) * direction):sum()
        end)(point)
        local _, mixed = sm.jvp(first, { point }, { direction })
        assert((nested - mixed):abs():max():get() <= 5e-4, label .. " HVP mismatch")
    end
    local x1 = double({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
    local x2 = double({ 1, 0, 2, 3, 4, 5, 6, 7 }, { 2, 4 })
    local weight = sm.ones({ 3, 3, 4 }, { dtype = "float32", device = device })
    local bias = double({ 1, 2, 3 }, { 3 })
    check_hvp("bilinear", function(a)
        return (sm.nn.bilinear(a, x2, weight, bias) * sm.nn.bilinear(a, x2, weight, bias)):sum()
    end, x1, double({ 0.1, -0.2, 0.3, 0.4, -0.5, 0.6 }, { 2, 3 }))
    local signal = double({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 4, 2 })
    check_hvp("fold1d", function(a)
        local y = sm.nn.fold1d(sm.nn.unfold1d(a, 2, { stride = 1 }), 4, 2, { stride = 1 })
        return (y * y):sum()
    end, signal, sm.ones({ 1, 4, 2 }, { dtype = "float32", device = device }))
    local volume = double({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 })
    local patches = sm.nn.unfold3d(volume, 2)
    check_hvp("fold3d", function(a)
        local y = sm.nn.fold3d(a, { 2, 2, 2 }, 2)
        return (y * y):sum()
    end, patches, sm.ones(patches:shape(), { dtype = "float32", device = device }))
    local image = double({ 1, 2, 3, 4 }, { 1, 2, 2, 1 })
    check_hvp("pad_reflect", function(a)
        local y = sm.nn.functional.pad(a, { 1, 1, 1, 1 }, { mode = "reflect" })
        return (y * y):sum()
    end, image, sm.ones({ 1, 2, 2, 1 }, { dtype = "float32", device = device }))
    local raw = double({ 2, 9, 0, 3 }, { 2, 2 })
    check_hvp("eigh_uplo", function(a)
        local values = sm.linalg.eigh(a, { uplo = "L" })
        return (values * values):sum()
    end, raw, sm.ones({ 2, 2 }, { dtype = "float32", device = device }))
end

print("PASS " .. device .. " nested reverse mode, mixed partials, Hessian-vector products, and unsupported rule errors")
