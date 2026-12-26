-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local device = arg[1] or "cpu"

local function tensor(values, shape)
    return sm.tensor(values, shape, { device = device })
end

local function scalar(value) return tensor({ value }, {}) end

local function fails(message, fn, ...)
    local ok, err = pcall(fn, ...)
    assert(not ok and tostring(err):find(message, 1, true), tostring(err))
end

local x, v = scalar(2), scalar(3)
local function cubic(a) return a * a * a end
local calls = 0
local value, tangent = sm.jvp(function(a)
    calls = calls + 1
    return cubic(a)
end, { x }, { v })
assert(calls == 1 and value:get() == 8 and tangent:get() == 36 and x.grad == nil)

-- Separate arguments may share storage and still have independent directions.
local _, first = sm.jvp(function(a, b) return a * 3 + b * 5 end, { x, x }, { v, false })
assert(first:get() == 9)
local _, no_grad = sm.no_grad(sm.jvp, cubic, { x }, { v })
assert(no_grad:get() == 36)
local _, stopped = sm.jvp(function(a) return a:detach() * a:detach() end, { x }, { v })
assert(stopped:get() == 0)

local direction = tensor({ 3, 4 }, { 2, 1 })
local a, b = tensor({ 1, 2 }, { 2, 1 }), tensor({ 10, 20, 30 }, { 1, 3 })
local _, broadcast = sm.jvp(function(left, right) return left + right end, { a, b }, { direction, false })
check.tensor(broadcast, { 2, 3 }, { 3, 3, 3, 4, 4, 4 })
local _, two_axes = sm.jvp(function(left, right) return (left + right):sum({ 1, 2 }) end,
    { a, b }, { direction, false })
assert(two_axes:get() == 21)

local matrix = tensor({ 5, 3, 2, 8, 4, 0 }, { 2, 3 })
local matrix_direction = tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 2 }):transpose(1, 2)
local _, strided = sm.jvp(function(input)
    return input:reshape({ 3, 2 }):transpose(1, 2):select(1, 2):slice(1, 1, 3, 2)
end, { matrix }, { matrix_direction })
check.tensor(strided, { 2 }, { 3, 6 })
local outputs, directions = sm.jvp(function(input)
    return input:topk(2, 2)
end, { matrix }, { matrix_direction })
check.tensor(outputs[1], { 2, 2 }, { 5, 3, 8, 4 })
check.tensor(directions[1], { 2, 2 }, { 1, 3, 2, 4 })
assert(outputs[2]:dtype() == "int64" and directions[2] == false)

local _, squared = sm.jvp(function(input)
    return input:matmul(input:transpose(1, 2))
end, { matrix }, { matrix_direction })
check.tensor(squared, { 2, 2 }, { 48, 54, 54, 64 })
local _, maximum = sm.jvp(function(input) return input:max() end,
    { tensor({ 2, 2, 1 }) }, { tensor({ 1, 5, 7 }) })
assert(maximum:get() == 3)
local _, constant_std = sm.jvp(function(z) return z:std() end, { tensor({ 2, 2 }) }, { tensor({ 1, 5 }) })
assert(constant_std:get() == 0)

local _, total_mean_direction = sm.jvp(function(value)
    return value:mean(nil, true)
end, { matrix }, { matrix_direction })
check.tensor(total_mean_direction, { 1, 1 }, { 3.5 }, 1e-6)
local _, total_sum_direction = sm.jvp(function(value)
    return value:sum(nil, true)
end, { matrix }, { matrix_direction })
check.tensor(total_sum_direction, { 1, 1 }, { 21 }, 1e-6)
local _, total_var_direction = sm.jvp(function(value)
    return value:var(nil, true)
end, { matrix }, { matrix_direction })
assert(total_var_direction:shape()[1] == 1 and total_var_direction:shape()[2] == 1)

local generator = sm.random.generator(41)
local input = tensor({ 1, 1, 1, 1, 1, 1, 1, 1 })
local dropped, dropout_direction = sm.jvp(function(z) return sm.nn.dropout(z, 0.5, generator) end, { input }, { input })
assert(generator:state_dict().block_low == 2)
for index = 1, 8 do assert(dropped:get(index) == dropout_direction:get(index)) end

local compiled = sm.jit(function(z) return z * z + z end)
assert(compiled(x):get() == 6)
local _, compiled_direction = sm.jvp(compiled, { x }, { v })
assert(compiled_direction:get() == 15)

local gradient, hv = sm.jvp(sm.grad(cubic), { x }, { v })
assert(gradient:get() == 12 and hv:get() == 36)
local reverse_of_forward = sm.grad(function(a0)
    local _, d = sm.jvp(cubic, { a0 }, { v })
    return d
end)
assert(reverse_of_forward(x):get() == 36)
local _, loss_direction = sm.jvp(function(z) return (sm.value_and_grad(cubic)(z)) end, { x }, { v })
assert(loss_direction:get() == 36)

local labels = sm.indices({ 2, 1 }, nil, { device = device })
local function loss(scores) return sm.nn.cross_entropy(scores, labels) end
local scores = matrix / 4
local _, hvp = sm.jvp(sm.grad(loss), { scores }, { matrix_direction })
local derivative = sm.grad(loss)
local step = 0.002
local finite_difference = (derivative(scores + step * matrix_direction)
    - derivative(scores - step * matrix_direction)) / (2 * step)
assert((hvp - finite_difference):abs():max():get() < 7e-5)
local _, fixed_label_direction = sm.jvp(sm.nn.cross_entropy, { scores, labels }, { matrix_direction, false })
assert(math.abs(fixed_label_direction:get() - (derivative(scores) * matrix_direction):sum():get()) < 2e-6)

local query = tensor({ 0.3, -0.5, 0.7, 0.2 }, { 1, 1, 2, 2 })
local key = tensor({ 0.4, 0.1, -0.9, 0.2 }, { 1, 1, 2, 2 })
local values = tensor({ 0.2, -0.3, 0.8, 0.5 }, { 1, 1, 2, 2 })
local query_direction = tensor({ 0.1, 0.3, -0.2, 0.4 }, { 1, 1, 2, 2 })
local function attention(q) return sm.nn.scaled_dot_product_attention(q, key, values, { causal = true }) end
local _, attention_direction = sm.no_grad(sm.jvp, attention, { query }, { query_direction })
local attention_reference = (attention(query + step * query_direction) - attention(query - step * query_direction))
    / (2 * step)
assert((attention_direction - attention_reference):abs():max():get() < 5e-5)

-- Forward-mode coverage for linear spatial primitives and pooling.
do
    local image = tensor({ 1, 2, 3, 4 }, { 1, 2, 2, 1 })
    local image_tangent = tensor({ 0.5, -1, 2, 3 }, { 1, 2, 2, 1 })
    local _, pooled_tangent = sm.jvp(function(value)
        return sm.nn.AvgPool2d(2)(value)
    end, { image }, { image_tangent })
    check.tensor(pooled_tangent, { 1, 1, 1, 1 }, { 1.125 })
    local sequence = tensor({ 1, 2, 3, 4 }, { 1, 4, 1 })
    local sequence_tangent = tensor({ 0.5, 0.25, -0.5, 2 }, { 1, 4, 1 })
    local layer1d = sm.nn.Conv1d(1, 1, 2, { bias = false, seed = 17, device = device })
    local _, conv1d_tangent = sm.jvp(function(value)
        return layer1d(value)
    end, { sequence }, { sequence_tangent })
    check.tensor(conv1d_tangent, { 1, 3, 1 },
        { layer1d(sequence_tangent):get(1, 1, 1), layer1d(sequence_tangent):get(1, 2, 1),
            layer1d(sequence_tangent):get(1, 3, 1) }, 0)
    local volume = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 })
    local volume_tangent = tensor({ 0.5, 0.25, 0.125, 1, -0.5, 2, 0.75, -1 }, { 1, 2, 2, 2, 1 })
    local layer3d = sm.nn.Conv3d(1, 1, 2, { bias = false, seed = 18, device = device })
    local _, conv3d_tangent = sm.jvp(function(value)
        return layer3d(value)
    end, { volume }, { volume_tangent })
    check.tensor(conv3d_tangent, { 1, 1, 1, 1, 1 }, { layer3d(volume_tangent):get(1, 1, 1, 1, 1) }, 0)
    local _, adaptive_tangent = sm.jvp(function(value)
        return sm.nn.AdaptiveAvgPool3d({ 1, 1, 1 })(value)
    end, { volume }, { volume_tangent })
    check.tensor(adaptive_tangent, { 1, 1, 1, 1, 1 }, { 0.390625 }, 1e-6)
    local _, max_tangent = sm.jvp(function(value)
        return sm.nn.MaxPool2d(2)(value)
    end, { image }, { image_tangent })
    check.tensor(max_tangent, { 1, 1, 1, 1 }, { 3 })
end

fails("matching primal and tangent shapes", sm.jvp, cubic, { x }, { a })
fails("float32 primal and tangent", sm.jvp, cubic, { labels }, { labels })
fails("nested jvp", sm.jvp, function(z) return sm.jvp(cubic, { z }, { v }) end, { x }, { v })
fails("in-place tensor writes", sm.jvp, function(z) return z:add_(1) end, { x }, { v })
local opaque = sm.custom_gradient(function(z) return z * z end, function(g) return g end)
fails("unavailable for custom_gradient", sm.jvp, opaque, { x }, { v })
local square = sm.custom_gradient(function(z)
    return z * z, { input = z }
end, function(saved, dy)
    return 2 * saved.input * dy
end, function(saved, _, tangent)
    return 2 * saved.input * tangent
end)
local square_value, square_tangent = sm.jvp(square, { x }, { v })
assert(square_value:get() == 4 and square_tangent:get() == 12)
local square_gradient, square_hvp = sm.jvp(sm.grad(square), { x }, { v })
assert(square_gradient:get() == 4 and square_hvp:get() == 6)
local remat_value, remat_direction = sm.jvp(sm.remat(cubic), { x }, { v })
assert(remat_value:get() == 8 and remat_direction:get() == 36)
fails("unavailable inside jvp; use sm.grad", sm.jvp, function(z) return cubic(z:requires_grad_()):backward() end,
    { x }, { v })

-- An intercepted failure in a tangent rule must restore forward recording.
local _, recovered = sm.jvp(function(z)
    fails("does not support casting", function() return z:cast("bfloat16") end)
    return z * z
end, { x }, { v })
assert(x:get() == 2 and recovered:get() == 12)

-- Forward-mode coverage for newer spatial, bilinear, UPLO, and padding paths.
do
    local first = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
    local second = tensor({ 1, 0, 2, 3, 4, 5, 6, 7 }, { 2, 4 })
    local weight = sm.ones({ 5, 3, 4 }, { device = device })
    local bias = tensor({ 1, 2, 3, 4, 5 }, { 5 })
    local _, bilinear_tangent = sm.jvp(function(a, b)
        return sm.nn.bilinear(a, b, weight, bias)
    end, { first, second }, { sm.ones({ 2, 3 }, { device = device }), sm.zeros({ 2, 4 }, { device = device }) })
    check.tensor(bilinear_tangent, { 2, 5 }, {
        18, 18, 18, 18, 18,
        66, 66, 66, 66, 66,
    }, 1e-5)
    local signal = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 4, 2 })
    local function fold1(value)
        return sm.nn.fold1d(sm.nn.unfold1d(value, 2, { stride = 1 }), 4, 2, { stride = 1 })
    end
    local _, fold1_tangent = sm.jvp(fold1, { signal }, { sm.ones({ 1, 4, 2 }, { device = device }) })
    check.tensor(fold1_tangent, { 1, 4, 2 }, { 1, 1, 2, 2, 2, 2, 1, 1 }, 0)
    local volume = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 })
    local function fold3(value)
        return sm.nn.fold3d(value, { 2, 2, 2 }, 2)
    end
    local patches = sm.nn.unfold3d(volume, 2)
    local patch_direction = sm.ones(patches:shape(), { device = device })
    local _, fold3_tangent = sm.jvp(fold3, { patches }, { patch_direction })
    check.tensor(fold3_tangent, { 1, 2, 2, 2, 1 },
        { 1, 1, 1, 1, 1, 1, 1, 1 }, 0)
    local raw = tensor({ 2, 9, 0, 3 }, { 2, 2 })
    local _, uplo_tangents = sm.jvp(function(value)
        return sm.linalg.eigh(value, { uplo = "L" })
    end, { raw }, { sm.ones({ 2, 2 }, { device = device }) })
    check.tensor(uplo_tangents[1], { 2 }, { 1, 1 }, 1e-5)
    assert(uplo_tangents[2]:shape()[1] == 2 and uplo_tangents[2]:shape()[2] == 2)
    local image = tensor({ 1, 2, 3, 4 }, { 1, 2, 2, 1 })
    local _, pad_tangent = sm.jvp(function(value)
        return sm.nn.functional.pad(value, { 1, 1, 1, 1 }, { mode = "reflect" })
    end, { image }, { sm.ones({ 1, 2, 2, 1 }, { device = device }) })
    check.tensor(pad_tangent, { 1, 4, 4, 1 }, {
        1, 1, 1, 1,
        1, 1, 1, 1,
        1, 1, 1, 1,
        1, 1, 1, 1,
    }, 0)
end

print("forward autodiff passed on " .. device)
