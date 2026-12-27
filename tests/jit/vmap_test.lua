-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local device = arg[1] or "cpu"

local function tensor(values, shape)
    return sm.tensor(values, shape, { device = device })
end

local function equal(actual, expected, tolerance)
    local left, right = actual:shape(), expected:shape()
    assert(#left == #right)
    for i, extent in ipairs(left) do assert(extent == right[i]) end
    if actual:numel() > 0 then assert((actual - expected):abs():max():get() <= (tolerance or 0)) end
end

local function fails(message, fn, ...)
    local ok, err = pcall(fn, ...)
    assert(not ok and tostring(err):find(message, 1, true), tostring(err))
end

local x = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
local calls = 0
local trace_total = sm.vmap(function(a)
    calls = calls + 1
    assert(a:shape()[1] == 3 and a:numel() == 3)
    return (a * a):sum()
end)
check.tensor(trace_total(x), { 2 }, { 14, 77 })
assert(calls == 1)

local scalar = tensor({ 2, 3 })
local row = tensor({ 10, 20, 30 })
local shifted = sm.vmap(function(a, b, factor) return a * factor + b end, { in_axes = { 1, false, false } })
check.tensor(shifted(scalar, row, 2), { 2, 3 }, { 14, 24, 34, 16, 26, 36 })
local same_argument = sm.vmap(function(a, b) return a:sum() + b:sum() end, { in_axes = { 1, 2 } })
local square = tensor({ 1, 2, 3, 4 }, { 2, 2 })
check.tensor(same_argument(square, square), { 2 }, { 7, 13 })

local function compare_axes(a, b)
    return (a + b):mean(1, true), b, a:argmax()
end
local map_columns = sm.vmap(compare_axes, { in_axes = { 2, false }, out_axes = { 2, false, 1 } })
local first, fixed, positions = map_columns(x:transpose(1, 2), row)
check.tensor(first, { 1, 2 }, { 22, 25 })
assert(fixed == row and positions:dtype() == "int64")
check.tensor(positions, { 2 }, { 3, 3 })

local broadcast = sm.vmap(function(a, b) return (a + b):max({ 1, 2 }, true) end)
local matrix = x:reshape({ 2, 1, 3 })
local offsets = tensor({ -3, 1, 5, 2 }, { 2, 2, 1 })
check.tensor(broadcast(matrix, offsets), { 2, 1, 1 }, { 4, 11 })
local _, types = sm.vmap(function(a) return a:min(), a:isfinite():all() end)(x)
assert(types:dtype() == "bool" and types:get(1) and types:get(2))

local reshaped = sm.vmap(function(a)
    return a:reshape({ 1, 3 }):expand({ 2, 3 }):transpose(1, 2):select(1, 2)
end, { in_axes = 2, out_axes = 2 })(x:transpose(1, 2))
check.tensor(reshaped, { 2, 2 }, { 2, 5, 2, 5 })
local joined = sm.vmap(function(a) return sm.concat({ a:slice(1, 2), row }, 1):cumsum(1) end)(x)
check.tensor(joined, { 2, 5 }, { 2, 5, 15, 35, 65, 5, 11, 21, 41, 71 })

local dot = sm.vmap(function(a, b) return a:matmul(b) end)
check.tensor(dot(x, x), { 2 }, { 14, 77 })
local cube = x:reshape({ 2, 1, 3 }):expand({ 2, 4, 3 })
local weights = tensor({ 0, 1, 1, 0, 1, 1 }, { 3, 2 })
local multiply = sm.vmap(function(a) return a:matmul(weights) end)
local _, allocations = check.allocations(function() return multiply(x) end)
assert(allocations == 1, "expected one matrix multiplication for the whole batch")
equal(dot(cube, weights:reshape({ 1, 3, 2 }):expand({ 2, 3, 2 })), cube:matmul(weights))

local labels = sm.indices({ 2, 1 }, nil, { device = device })
local function sample_loss(sample, label, w)
    return sm.nn.cross_entropy(sample:matmul(w), label)
end
local losses = sm.vmap(sample_loss, { in_axes = { 1, 1, false } })
local function loop(inputs, fixed_weights)
    local values = {}
    for i = 1, 2 do values[i] = sample_loss(inputs:select(1, i), labels:select(1, i), fixed_weights) end
    return sm.stack(values, 1)
end
equal(losses(x, labels, weights), loop(x, weights), 2e-6)
local da, dw = sm.grad(function(a, w) return losses(a, labels, w):sum() end)(x, weights)
local expected_da, expected_dw = sm.grad(function(a, w) return loop(a, w):sum() end)(x, weights)
equal(da, expected_da, 2e-6)
equal(dw, expected_dw, 2e-6)
local _, tangent = sm.jvp(function(a) return losses(a, labels, weights) end, { x }, { x })
local _, loop_tangent = sm.jvp(function(a) return loop(a, weights) end, { x }, { x })
equal(tangent, loop_tangent, 2e-6)

local ignored_labels = sm.indices({ 2, 0 }, nil, { device = device })
local masked_loss = sm.vmap(function(a, y) return sm.nn.cross_entropy(a, y, { ignore_index = 0 }) end)
local logits = x:matmul(weights)
check.tensor(masked_loss(logits, ignored_labels), { 2 },
    { sm.nn.cross_entropy(logits:select(1, 1), ignored_labels:select(1, 1)):get(), 0 }, 2e-6)
local tabled_lookup = sm.vmap(function(w, ids) return sm.gather(w, 1, ids) end)
local table_values = x:reshape({ 2, 3, 1 })
local lookup_ids = sm.indices({ 3, 1, 2, 3 }, { 2, 2, 1 }, { device = device })
check.tensor(tabled_lookup(table_values, lookup_ids), { 2, 2, 1 }, { 3, 1, 5, 6 })

local separate_weights = weights:reshape({ 1, 3, 2 }):expand({ 2, 3, 2 })
local parameter_grads = sm.grad(function(parameters)
    return sm.vmap(sample_loss)(x, labels, parameters):sum()
end)(separate_weights)
for i = 1, 2 do
    local expected = sm.grad(function(w) return sample_loss(x:select(1, i), labels:select(1, i), w) end)(weights)
    equal(parameter_grads:select(1, i), expected, 2e-6)
end

local nested = sm.vmap(sm.vmap(function(a, b) return a * 2 + b end, { in_axes = { 1, false } }),
    { in_axes = { 1, false } })
local grid = x:reshape({ 2, 3, 1 })
equal(nested(grid, row), grid * 2 + row)
local nested_closure = sm.vmap(function(a)
    return sm.vmap(function(b) return b + a:sum() end)(a)
end)
check.tensor(nested_closure(x), { 2, 3 }, { 7, 8, 9, 19, 20, 21 })
local compiled = sm.jit(sm.vmap(function(a, b) return (a * b):sum() end))
check.tensor(compiled(x, x), { 2 }, { 14, 77 })
check.tensor(compiled(x * 2, x), { 2 }, { 28, 154 })

local unmapped = sm.vmap(function() return row end, { axis_size = 2 })
check.tensor(unmapped(), { 2, 3 }, { 10, 20, 30, 10, 20, 30 })
local empty = tensor({}, { 0, 3 })
check.tensor(trace_total(empty), { 0 }, {})

fails("axis sizes must match", dot, x, tensor({ 1, 2, 3 }, { 1, 3 }))
fails("input axis out of range", sm.vmap(function(a) return a end, { in_axes = 3 }), x)
fails("output axis out of range", sm.vmap(function(a) return a:sum() end, { out_axes = 2 }), x)
fails("unmapped output", sm.vmap(function(a) return a end, { out_axes = false }), x)
fails("at least one mapped input", sm.vmap(function(a) return a end, { in_axes = false }), x)
fails("reading tensor values is unavailable inside sm.vmap", sm.vmap(function(a) return a * a:get(1) end), x)
fails("in-place operators is unavailable inside sm.vmap", sm.vmap(function(a) return a:add_(1) end), x)
fails("random operations are unavailable", sm.vmap(function(a) return sm.nn.dropout(a, 0.5, 42) end), x)
do
    local nonzero_input = tensor({ 1, 0, 2, 0, 3, 0 }, { 2, 3 })
    local coordinates, counts = sm.vmap(function(row)
        return row:nonzero({ capacity = 3 })
    end)(nonzero_input)
    check.tensor(coordinates, { 2, 3, 1 }, { 1, 3, 0, 2, 0, 0 }, 0)
    check.tensor(counts:cast("float32"), { 2 }, { 2, 1 }, 0)
    local compiled_nonzero = sm.jit(sm.vmap(function(row) return row:nonzero({ capacity = 3 }) end))
    local compiled_coordinates, compiled_counts = compiled_nonzero(nonzero_input)
    check.tensor(compiled_coordinates, { 2, 3, 1 }, { 1, 3, 0, 2, 0, 0 }, 0)
    check.tensor(compiled_counts:cast("float32"), { 2 }, { 2, 1 }, 0)
end
do
    local row_grad = sm.vmap(sm.grad(function(a) return (a * a):sum() end))
    check.tensor(row_grad(x), { 2, 3 }, { 2, 4, 6, 8, 10, 12 })
    local inline_grad = sm.vmap(function(a)
        return sm.grad(function(value) return (value * value):sum() end)(a)
    end)
    check.tensor(inline_grad(x), { 2, 3 }, { 2, 4, 6, 8, 10, 12 })
    local value_and_grad = sm.vmap(function(a)
        local value, gradients = sm.value_and_grad(function(v) return (v * v):sum() end)(a)
        return value, gradients[1]
    end)
    local values, gradients = value_and_grad(x)
    check.tensor(values, { 2 }, { 14, 77 })
    check.tensor(gradients, { 2, 3 }, { 2, 4, 6, 8, 10, 12 })
    local axis_grad = sm.vmap(sm.grad(function(a) return (a * a):sum() end), { out_axes = 2 })
    check.tensor(axis_grad(x), { 3, 2 }, { 2, 8, 4, 10, 6, 12 })
    local composed = sm.grad(function(a)
        return sm.vmap(function(row)
            return sm.grad(function(v) return (v * v):sum() end)(row)
        end)(a):sum()
    end)(x)
    check.tensor(composed, { 2, 3 }, { 2, 2, 2, 2, 2, 2 })
    local cubic = sm.custom_gradient(function(a)
        return a * a * a, { squared = a * a }
    end, function(saved, dy) return 3 * saved.squared * dy end)
    local mapped_cubic = sm.vmap(function(row) return cubic(row) end)
    check.tensor(mapped_cubic(x), { 2, 3 }, { 1, 8, 27, 64, 125, 216 })
    local cubic_grad = sm.grad(function(a)
        return sm.vmap(function(row) return cubic(row) end)(a):sum()
    end)(x)
    check.tensor(cubic_grad, { 2, 3 }, { 3, 12, 27, 48, 75, 108 })
    local compiled_row = sm.jit(function(row) return row * row + row end)
    local mapped_compiled = sm.vmap(compiled_row)
    check.tensor(mapped_compiled(x), { 2, 3 }, { 2, 6, 12, 20, 30, 42 })
    local row_square = sm.register_op("vmap_test::row_square", {
        forward = { [device] = function(_, value) return value * value end },
    })
    local mapped_operator = sm.vmap(function(row) return row_square(row) end)
    check.tensor(mapped_operator(x), { 2, 3 }, { 1, 4, 9, 16, 25, 36 })
    fails("autograd fallback requires a positive", sm.vmap(sm.grad(function(a) return a:sum() end),
        { in_axes = false, axis_size = 0 }), x)
    local constant_output = tensor({ 7, 8, 9 }, { 3 })
    local fallback_unmapped = sm.vmap(function(row)
        local gradient = sm.grad(function(value) return (value * value):sum() end)(row)
        return gradient, constant_output
    end, { out_axes = { 1, false } })
    local mapped_gradient, unchanged = fallback_unmapped(x)
    check.tensor(mapped_gradient, { 2, 3 }, { 2, 4, 6, 8, 10, 12 })
    check.tensor(unchanged, { 3 }, { 7, 8, 9 })
    fails("unmapped output", sm.vmap(function(row)
        return sm.grad(function(value) return (value * value):sum() end)(row)
    end, { out_axes = false }), x)
end
check.tensor(trace_total(x), { 2 }, { 14, 77 })

-- Spatial primitives (convolution/unfold/fold and pooling) flatten the vmap
-- batch with the native batch axis inside their batching rules.
do
    local function spatial_tensor(values, shape)
        return sm.tensor(values, shape, { device = device })
    end
    local function verify_spatial(name, layer, input, tolerance)
        local mapped = sm.vmap(function(example) return layer(example) end)(input)
        local pieces = {}
        for index = 1, input:shape()[1] do pieces[index] = layer(input:select(1, index)) end
        local expected = sm.stack(pieces, 1)
        equal(mapped, expected, tolerance or 0)
        return mapped
    end
    local image_values = {}
    for index = 1, 36 do image_values[index] = index / 10 end
    local images = spatial_tensor(image_values, { 2, 2, 3, 3, 1 })
    local max_pool = sm.nn.MaxPool2d(2)
    local max_pooled = verify_spatial("vmap MaxPool2d", max_pool, images)
    local avg_pool = sm.nn.AvgPool2d(2)
    verify_spatial("vmap AvgPool2d", avg_pool, images)
    local compiled_pool = sm.jit(sm.vmap(function(example) return max_pool(example) end))
    equal(compiled_pool(images), max_pooled, 0)
    local mapped_grad = sm.grad(function(value)
        return sm.vmap(function(example) return max_pool(example):sum() end)(value):sum()
    end)(images)
    local loop_grad = sm.grad(function(value)
        local total = max_pool(value:select(1, 1)):sum()
        return total + max_pool(value:select(1, 2)):sum()
    end)(images)
    equal(mapped_grad, loop_grad, 0)
    local conv = sm.nn.Conv2d(1, 2, 2, { bias = false, seed = 42, device = device })
    verify_spatial("vmap Conv2d", conv, images, 2e-5)
    local depthwise = sm.nn.Conv2d(2, 2, 3, { groups = 2, bias = false, seed = 43, device = device })
    local channels = spatial_tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
        17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36 }, { 2, 1, 3, 3, 2 })
    verify_spatial("vmap depthwise Conv2d", depthwise, channels, 2e-5)
    local conv_grad = sm.grad(function(value)
        return sm.vmap(function(example) return conv(example):sum() end)(value):sum()
    end)(images)
    local conv_loop_grad = sm.grad(function(value)
        return conv(value:select(1, 1)):sum() + conv(value:select(1, 2)):sum()
    end)(images)
    equal(conv_grad, conv_loop_grad, 2e-5)
    local one_d_values = {}
    for index = 1, 12 do one_d_values[index] = index / 5 end
    local sequence_batch = spatial_tensor(one_d_values, { 2, 2, 3, 1 })
    local conv1d = sm.nn.Conv1d(1, 2, 2, { bias = false, seed = 44, device = device })
    verify_spatial("vmap Conv1d", conv1d, sequence_batch, 2e-5)
    local transpose2d = sm.nn.ConvTranspose2d(1, 2, 2, { bias = false, seed = 45, device = device })
    verify_spatial("vmap ConvTranspose2d", transpose2d, images, 2e-5)
    local grouped_transpose = sm.nn.ConvTranspose2d(2, 2, 2, { groups = 2, bias = false, seed = 46, device = device })
    verify_spatial("vmap grouped ConvTranspose2d", grouped_transpose, channels, 2e-5)
    local transpose1d = sm.nn.ConvTranspose1d(1, 2, 2, { bias = false, seed = 47, device = device })
    verify_spatial("vmap ConvTranspose1d", transpose1d, sequence_batch, 2e-5)
    local volume_values = {}
    for index = 1, 16 do volume_values[index] = index / 10 end
    local volumes = spatial_tensor(volume_values, { 2, 1, 2, 2, 2, 1 })
    local max_pool3 = sm.nn.MaxPool3d(2)
    verify_spatial("vmap MaxPool3d", max_pool3, volumes)
    local avg_pool3 = sm.nn.AvgPool3d(2)
    verify_spatial("vmap AvgPool3d", avg_pool3, volumes)
    local adaptive_pool3 = sm.nn.AdaptiveAvgPool3d({ 1, 1, 1 })
    verify_spatial("vmap AdaptiveAvgPool3d", adaptive_pool3, volumes, 1e-6)
end

-- New C2 movement/indexing composites lower through their primitive rules;
-- dynamic/eager-only ops report explicit vmap errors.
do
    local values = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 2, 2 })
    local moved = sm.vmap(function(example)
        return sm.tril(sm.flip(sm.roll(example, 1, 1), 1))
    end)(values)
    local expected = {}
    for index = 1, 2 do
        expected[index] = sm.tril(sm.flip(sm.roll(values:select(1, index), 1, 1), 1))
    end
    equal(moved, sm.stack(expected, 1), 0)
    local lookup = sm.indices({ 2, 1 }, { 2 }, { device = device })
    local selected = sm.vmap(function(example) return sm.index_select(example, 1, lookup) end)(values)
    equal(selected, sm.stack({ values:select(1, 1):index_select(1, lookup),
        values:select(1, 2):index_select(1, lookup) }, 1), 0)
    local sorted = tensor({ 1, 2, 3, 4 }, { 4 })
    local queries = tensor({ 0.5, 2.5, 4.5, 1.5, 3.5, 1 }, { 2, 3 })
    local positions = sm.vmap(function(row) return sm.searchsorted(sorted, row) end)(queries)
    equal(positions:cast("float32"), sm.stack({ sm.searchsorted(sorted, queries:select(1, 1)),
        sm.searchsorted(sorted, queries:select(1, 2)) }, 1):cast("float32"), 0)
    local labels = sm.indices({ 1, 2, 3, 2, 1, 3 }, { 2, 3 }, { device = device, dtype = "int64" })
    local hot = sm.vmap(function(row) return sm.one_hot(row, 3) end)(labels)
    equal(hot, sm.stack({ sm.one_hot(labels:select(1, 1), 3),
        sm.one_hot(labels:select(1, 2), 3) }, 1), 0)
    fails("nonzero without a capacity is unavailable inside sm.vmap", sm.vmap(function(row)
        return sm.masked_select(row, row:gt(2):cast("bool"))
    end), labels:cast("float32"))
    fails("reading tensor values is unavailable inside sm.vmap", sm.vmap(function(row)
        return sm.bincount(row)
    end), labels)
end

do
    local scatter_input = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
    local scatter_mask = sm.tensor({ true, false, true, false, true, false }, { 2, 3 },
        { device = device, dtype = "bool" })
    local scatter_source = tensor({ 9, 8, 7, 6, 5, 4 }, { 2, 3 })
    local mapped = sm.vmap(function(row, row_mask, row_source)
        return sm.masked_scatter(row, row_mask, row_source)
    end)(scatter_input, scatter_mask, scatter_source)
    check.tensor(mapped, { 2, 3 }, { 9, 2, 8, 4, 6, 6 }, 0)
    local row_mask = sm.tensor({ true, false, true }, { 3 }, { device = device, dtype = "bool" })
    local broadcast = sm.vmap(function(row, row_source)
        return sm.masked_scatter(row, row_mask, row_source)
    end)(scatter_input, scatter_source)
    check.tensor(broadcast, { 2, 3 }, { 9, 2, 8, 6, 5, 5 }, 0)
end

-- Unsqueeze/squeeze batching rules preserve mapped axes and unlock linalg composites.
do
    local squeezed = sm.vmap(function(sample) return sample:squeeze() end)(tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 1, 3, 1 }))
    equal(squeezed, tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }), 0)
    local expanded = sm.vmap(function(sample) return sample:unsqueeze(-1) end)(tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }))
    assert(table.concat(expanded:shape(), "x") == "2x3x1")
    local matrices = sm.stack({
        sm.tensor({ 4, 1, 2, 3 }, { 2, 2 }, { device = device, dtype = "float64" }),
        sm.tensor({ 1, 2, 3, 5 }, { 2, 2 }, { device = device, dtype = "float64" }),
    }, 1)
    local rhs = sm.tensor({ 1, 2 }, { 2 }, { device = device, dtype = "float64" })
    local function check_pair(fn, label, tolerance)
        local e1, e2 = fn(matrices:select(1, 1))
        local f1, f2 = fn(matrices:select(1, 2))
        local multiple = e2 ~= nil
        local m1, m2 = sm.vmap(function(sample)
            if multiple then
                local a, b = fn(sample)
                return a, b
            end
            return fn(sample)
        end)(matrices)
        equal(m1:select(1, 1), e1, tolerance or 0)
        equal(m1:select(1, 2), f1, tolerance or 0)
        if e2 ~= nil then
            equal(m2:select(1, 1), e2, tolerance or 0)
            equal(m2:select(1, 2), f2, tolerance or 0)
        end
    end
    check_pair(function(v) return sm.linalg.inv(v) end, "inv", 1e-9)
    check_pair(function(v) return sm.linalg.det(v) end, "det", 1e-9)
    check_pair(function(v) return sm.linalg.qr(v) end, "qr", 1e-9)
    check_pair(function(v) return sm.linalg.svd(v) end, "svd", 1e-9)
    check_pair(function(v) return sm.linalg.pinv(v) end, "pinv", 1e-9)
    check_pair(function(v) return sm.linalg.matrix_power(v, 2) end, "matrix_power", 1e-9)
    check_pair(function(v) return sm.linalg.solve(v, rhs) end, "solve", 1e-9)
    check_pair(function(v) return sm.linalg.solve_triangular(v, rhs, { upper = true }) end, "triangular", 1e-9)
    local eigh_input = sm.stack({
        sm.tensor({ 2, 1, 1, 2 }, { 2, 2 }, { device = device, dtype = "float64" }),
        sm.tensor({ 3, 1, 1, 4 }, { 2, 2 }, { device = device, dtype = "float64" }),
    }, 1)
    local eigvals, eigvecs = sm.vmap(function(v) local a, b = sm.linalg.eigh(v); return a, b end)(eigh_input)
    local e0a, e0b = sm.linalg.eigh(eigh_input:select(1, 1)); local e1a, e1b = sm.linalg.eigh(eigh_input:select(1, 2))
    equal(eigvals:select(1, 1), e0a, 1e-9); equal(eigvals:select(1, 2), e1a, 1e-9)
    equal(eigvecs:select(1, 1), e0b, 1e-9); equal(eigvecs:select(1, 2), e1b, 1e-9)
end

do
    local matrices = sm.stack({
        sm.tensor({ 4, 1, 2, 3 }, { 2, 2 }, { device = device, dtype = "float64" }),
        sm.tensor({ 1, 2, 3, 5 }, { 2, 2 }, { device = device, dtype = "float64" }),
    }, 1)
    local vectors = sm.stack({
        sm.tensor({ 1, 2 }, { 2 }, { device = device, dtype = "float64" }),
        sm.tensor({ 2, 4 }, { 2 }, { device = device, dtype = "float64" }),
    }, 1)
    local mapped_p, mapped_l, mapped_u = sm.vmap(function(matrix)
        return sm.linalg.lu(matrix)
    end)(matrices)
    local quick_p, quick_l, quick_u = sm.linalg.lu(matrices:select(1, 1))
    equal(mapped_p:select(1, 1), quick_p, 1e-9)
    equal(mapped_l:select(1, 1), quick_l, 1e-9)
    equal(mapped_u:select(1, 1), quick_u, 1e-9)
    assert(mapped_p:shape()[1] == 2 and mapped_l:shape()[1] == 2 and mapped_u:shape()[1] == 2)
    local mapped_empty, mapped_qr = sm.vmap(function(matrix)
        return sm.linalg.qr(matrix, { mode = "r" })
    end)(matrices)
    local qr_empty, qr_r = sm.linalg.qr(matrices:select(1, 1), { mode = "r" })
    equal(mapped_qr:select(1, 1), qr_r, 1e-9)
    assert(table.concat(mapped_empty:shape(), "x") == "2x0" and mapped_qr:shape()[1] == 2)
    local mapped_solve = sm.vmap(function(matrix, vector)
        local pmat, lower, upper = sm.linalg.lu(matrix)
        return sm.linalg.lu_solve(pmat, lower, upper, vector)
    end, { in_axes = { 1, 1 } })(matrices, vectors)
    local solve_first = sm.linalg.lu_solve(quick_p, quick_l, quick_u, vectors:select(1, 1))
    equal(mapped_solve:select(1, 1), solve_first, 1e-9)
    assert(mapped_solve:shape()[1] == 2 and mapped_solve:shape()[2] == 2)
end

-- Recurrent modules create zero states through batched default-state rules.
do
    local values = {}
    for index = 1, 24 do values[index] = index / 7 end
    local sequence = tensor(values, { 2, 1, 4, 3 })
    local modules = {
        { "LSTM", sm.nn.LSTM(3, 5, { seed = 7, device = device }) },
        { "GRU", sm.nn.GRU(3, 5, { seed = 8, device = device }) },
        { "RNN", sm.nn.RNN(3, 5, { seed = 9, device = device }) },
        { "stacked LSTM", sm.nn.LSTM(3, 5, { seed = 10, device = device, num_layers = 2, bidirectional = true }) },
    }
    for _, entry in ipairs(modules) do
        local name, module = entry[1], entry[2]
        local mapped, mapped_hidden = sm.vmap(function(sample)
            local output, hidden = module(sample)
            return output, hidden
        end)(sequence)
        local first, first_hidden = module(sequence:select(1, 1))
        local second, second_hidden = module(sequence:select(1, 2))
        equal(mapped:select(1, 1), first, 2e-5)
        equal(mapped:select(1, 2), second, 2e-5)
        equal(mapped_hidden:select(1, 1), first_hidden, 2e-5)
        equal(mapped_hidden:select(1, 2), second_hidden, 2e-5)
    end
    local cell_values = {}
    for index = 1, 6 do cell_values[index] = index / 5 end
    local cell_input = tensor(cell_values, { 2, 1, 3 })
    for _, module in ipairs({ sm.nn.LSTMCell(3, 4, { seed = 11, device = device }),
        sm.nn.GRUCell(3, 4, { seed = 12, device = device }),
        sm.nn.RNNCell(3, 4, { seed = 13, device = device }) }) do
        local mapped_hidden = sm.vmap(function(sample) return module(sample) end)(cell_input)
        equal(mapped_hidden:select(1, 1), module(cell_input:select(1, 1)), 2e-5)
        equal(mapped_hidden:select(1, 2), module(cell_input:select(1, 2)), 2e-5)
    end
    local lstm = sm.nn.LSTM(3, 5, { seed = 14, device = device })
    local state_values = {}
    for index = 1, 24 do state_values[index] = index / 11 end
    local sequence_input = tensor(state_values, { 2, 1, 4, 3 })
    local hidden = sm.zeros({ 2, 1, 5 }, { device = device })
    local cell = sm.zeros({ 2, 1, 5 }, { device = device })
    local mapped_out, mapped_h, mapped_c = sm.vmap(function(sample, h, c)
        local output, next_h, next_c = lstm(sample, h, c)
        return output, next_h, next_c
    end)(sequence, hidden, cell)
    local first, first_h, first_c = lstm(sequence:select(1, 1), hidden:select(1, 1), cell:select(1, 1))
    local second, second_h, second_c = lstm(sequence:select(1, 2), hidden:select(1, 2), cell:select(1, 2))
    equal(mapped_out:select(1, 1), first, 2e-5); equal(mapped_out:select(1, 2), second, 2e-5)
    equal(mapped_h:select(1, 1), first_h, 2e-5); equal(mapped_h:select(1, 2), second_h, 2e-5)
    equal(mapped_c:select(1, 1), first_c, 2e-5); equal(mapped_c:select(1, 2), second_c, 2e-5)
end

do
    local document_ids = sm.indices({ 1, 1, 0, 2, 2, 2, 0, 1 }, { 2, 4 }, { device = device })
    local mapped_masks = sm.vmap(function(row) return sm.data.document_mask(row, { causal = true }) end)(document_ids)
    local expected_masks = sm.stack({
        sm.data.document_mask(document_ids:select(1, 1), { causal = true }),
        sm.data.document_mask(document_ids:select(1, 2), { causal = true }),
    }, 1)
    equal(mapped_masks, expected_masks, 0)
    local position_mask = require("snowmoon.ops.composites.attention_position_mask")
    local key_positions = sm.indices({ 0, 1, 2, 3, 1, 2, 3, 4 }, { 2, 4 }, { device = device })
    local mapped_positions = sm.vmap(function(row) return position_mask(row, 4, 2, 3, 1) end)(key_positions)
    local expected_positions = sm.stack({
        position_mask(key_positions:select(1, 1), 4, 2, 3, 1),
        position_mask(key_positions:select(1, 2), 4, 2, 3, 1),
    }, 1)
    equal(mapped_positions, expected_positions, 0)
    local rope_positions = sm.indices({ 0, 1, 2, 3, 4, 5, 6, 7 }, { 2, 4 }, { device = device })
    local mapped_tables = sm.vmap(function(row)
        return sm.nn.rope_tables(row, { dims = 4, base = 10000, device = device })
    end)(rope_positions)
    local expected_tables = sm.stack({
        sm.nn.rope_tables(rope_positions:select(1, 1), { dims = 4, base = 10000, device = device }),
        sm.nn.rope_tables(rope_positions:select(1, 2), { dims = 4, base = 10000, device = device }),
    }, 1)
    equal(mapped_tables, expected_tables, 0)
end

do
    local normalized = sm.nn.BatchNorm(2, { device = device, epsilon = 1, momentum = 0.25 }):eval()
    sm.no_grad(function()
        normalized.weight:set_(1.5, 1):set_(0.75, 2)
        normalized.bias:set_(0.25, 1):set_(-0.5, 2)
        normalized.running_mean:set_(0.5, 1):set_(1, 2)
        normalized.running_var:set_(2.25, 1):set_(3.75, 2)
    end)
    local batch = tensor({ 1, 2, 3, 6, 4, 2, 5, 4 }, { 2, 2, 2 })
    local mapped = sm.vmap(function(sample) return normalized(sample) end)(batch)
    for index = 1, 2 do
        equal(mapped:select(1, index), normalized(batch:select(1, index)), 1e-5)
    end
    local weights = tensor({ 1, 2, 3, 4, 5, 6, 2, 1 }, { 2, 2, 2 })
    local eager_input = batch:select(1, 1):clone():requires_grad_()
    local eager_loss = (normalized(eager_input) * weights:select(1, 1)):sum()
    eager_loss:backward()
    local mapped_input = batch:clone():requires_grad_()
    local mapped_loss = (sm.vmap(function(sample) return normalized(sample) end)(mapped_input) * weights):sum()
    mapped_loss:backward()
    equal(mapped_input.grad:select(1, 1), eager_input.grad, 2e-5)
end

do
    local batched = tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }, { 2, 2, 3 })
    local batched_indices = sm.indices({ 1, 2, 2, 1, 2, 1, 1, 2 }, { 2, 2, 2 }, { device = device })
    local batched_updates = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 2, 2 })
    local batched_rows = sm.indices({ 1, 2, 2, 1 }, { 2, 2 }, { device = device })
    local batched_columns = sm.tensor({ 10, 20, 30, 40, 50, 60, 70, 80 }, { 2, 2, 2 },
        { device = device })
    local function expect_mapped(fn, ...)
        local inputs = { ... }
        local expected = {}
        for example = 1, 2 do
            local selected = {}
            for index, value in ipairs(inputs) do
                selected[index] = value:select(1, example)
            end
            expected[example] = fn(unpack(selected))
        end
        return sm.stack(expected, 1)
    end
    local mapped_gather = sm.vmap(function(values, indices)
        return sm.gather(values, 2, indices)
    end)(batched, batched_indices)
    equal(mapped_gather, expect_mapped(function(values, indices)
        return sm.gather(values, 2, indices)
    end, batched, batched_indices), 0)
    local mapped_take = sm.vmap(function(values, indices)
        return sm.take_along_axis(values, 2, indices)
    end)(batched, batched_indices)
    equal(mapped_take, expect_mapped(function(values, indices)
        return sm.take_along_axis(values, 2, indices)
    end, batched, batched_indices), 0)
    local mapped_scatter = sm.vmap(function(values, indices, updates)
        return sm.scatter(values, 2, indices, updates)
    end)(batched, batched_indices, batched_updates)
    equal(mapped_scatter, expect_mapped(function(values, indices, updates)
        return sm.scatter(values, 2, indices, updates)
    end, batched, batched_indices, batched_updates), 0)
    local mapped_scatter_add = sm.vmap(function(values, indices, updates)
        return sm.scatter_add(values, 2, indices, updates)
    end)(batched, batched_indices, batched_updates)
    equal(mapped_scatter_add, expect_mapped(function(values, indices, updates)
        return sm.scatter_add(values, 2, indices, updates)
    end, batched, batched_indices, batched_updates), 0)
    local mapped_fill = sm.vmap(function(values, indices)
        return sm.index_fill(values, 2, indices, 9)
    end)(batched, batched_rows)
    equal(mapped_fill, expect_mapped(function(values, indices)
        return sm.index_fill(values, 2, indices, 9)
    end, batched, batched_rows), 0)
    local mapped_copy = sm.vmap(function(values, indices, source)
        return sm.index_copy(values, 2, indices, source)
    end)(batched, batched_rows, batched_columns)
    equal(mapped_copy, expect_mapped(function(values, indices, source)
        return sm.index_copy(values, 2, indices, source)
    end, batched, batched_rows, batched_columns), 0)
    local mapped_add = sm.vmap(function(values, indices, source)
        return sm.index_add(values, 2, indices, source)
    end)(batched, batched_rows, batched_columns)
    equal(mapped_add, expect_mapped(function(values, indices, source)
        return sm.index_add(values, 2, indices, source)
    end, batched, batched_rows, batched_columns), 0)
    local tile_input = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 2, 2 })
    local mapped_tile = sm.vmap(function(values) return sm.tile(values, { 1, 2 }) end)(tile_input)
    equal(mapped_tile, expect_mapped(function(values) return sm.tile(values, { 1, 2 }) end, tile_input), 0)
    local mapped_normalize = sm.vmap(function(values)
        return sm.nn.functional.normalize(values, { axis = 2, p = 2 })
    end)(batched)
    equal(mapped_normalize, expect_mapped(function(values)
        return sm.nn.functional.normalize(values, { axis = 2, p = 2 })
    end, batched), 1e-5)
    local mapped_layer_norm = sm.vmap(function(values)
        return sm.nn.functional.layer_norm(values, { normalized_shape = 3 })
    end)(batched)
    equal(mapped_layer_norm, expect_mapped(function(values)
        return sm.nn.functional.layer_norm(values, { normalized_shape = 3 })
    end, batched), 1e-5)
end

do
    local matrices = sm.stack({
        tensor({ 0, 1, 0, 0 }, { 2, 2 }, { device = device, dtype = "float64" }),
        tensor({ 0, 2, 0, 0 }, { 2, 2 }, { device = device, dtype = "float64" }),
    }, 1)
    local mapped = sm.vmap(function(value) return sm.linalg.matrix_exp(value) end)(matrices)
    local expected = sm.stack({
        sm.linalg.matrix_exp(matrices:select(1, 1)),
        sm.linalg.matrix_exp(matrices:select(1, 2)),
    }, 1)
    equal(mapped, expected, 1e-10)
end

do
    local inputs = sm.tensor({ 0.25, -0.5, 0.75, 0.1, -0.2, 0.4 }, { 3, 2 }, { device = device })
    local key = sm.random.key(1234)
    local sampled = sm.vmap(function(value)
        return sm.rand(value:shape(), key, { device = value:device() })
    end)(inputs)
    assert(table.concat(sampled:shape(), "x") == "3x2")
    local expected_sample = sm.rand({ 2 }, key, { device = device })
    for index = 1, 3 do
        equal(sampled:select(1, index), expected_sample, 0)
    end
    local generator = sm.random.generator(17)
    local seeded = sm.vmap(function(value)
        return value + sm.rand(value:shape(), generator, { device = value:device() })
    end)(inputs)
    local expected_generator = sm.random.generator(17)
    for index = 1, 3 do
        local expected_seeded = sm.rand({ 2 }, expected_generator, { device = device })
        equal(seeded:select(1, index), inputs:select(1, index) + expected_seeded, 0)
    end
    local dropped = sm.vmap(function(value)
        return sm.nn.dropout(value, 0.5, key)
    end)(inputs)
    for index = 1, 3 do
        equal(dropped:select(1, index), sm.nn.dropout(inputs:select(1, index), 0.5, key), 0)
    end
    local gradient = sm.grad(function(value)
        local mapped = sm.vmap(function(row)
            return (row * sm.rand(row:shape(), key, { device = row:device() })):sum()
        end)(value)
        return mapped:sum()
    end)(inputs)
    local weights = sm.rand({ 2 }, key, { device = device })
    for index = 1, 3 do equal(gradient:select(1, index), weights, 0) end
end

do
    local ctc_logits = tensor({
        0.7, 0.1, -0.2, -0.1, 0.9, 0.2,
        0.8, 0.3, -0.4, -0.3, 0.2, 0.7,
    }, { 2, 1, 2, 3 })
    local mapped_ctc = sm.vmap(function(sample)
        return sm.nn.ctc_loss(sample, { { 2 } }, nil, 1)
    end)(ctc_logits)
    local expected_ctc = sm.stack({
        sm.nn.ctc_loss(ctc_logits:select(1, 1), { { 2 } }, nil, 1),
        sm.nn.ctc_loss(ctc_logits:select(1, 2), { { 2 } }, nil, 1),
    }, 1)
    equal(mapped_ctc, expected_ctc, 1e-6)
end

print("automatic batching (including spatial conv/pool/fold, linalg, recurrent, masks, RoPE, and C2 movement ops) passed on " .. device)
