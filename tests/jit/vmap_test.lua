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
fails("no batching rule for nonzero_fixed", sm.vmap(function(a) return (a:nonzero({ capacity = 3 })) end), x)
fails("unavailable inside sm.vmap", sm.vmap(sm.grad(function(a) return a:sum() end)), x)
check.tensor(trace_total(x), { 2 }, { 14, 77 })

print("automatic batching passed on " .. device)
