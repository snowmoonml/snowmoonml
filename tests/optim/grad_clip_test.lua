-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local function tensor(values, shape)
    return sm.tensor(values, shape, { device = device })
end

local function equal(actual, expected)
    check.tensor(actual, expected:shape(), expected:reshape({ expected:numel() }):to_table())
end

local clip_in_place, clipped = sm.optim.clip_grad_norm_, sm.optim.clip_by_global_norm
local a, b, skipped = tensor({ 7 }), tensor({ 8 }), tensor({ 9 })
a.grad, b.grad = tensor({ 3 }), tensor({ 4 })
local input = { a.grad, false, b.grad }
local result, norm = clipped(input, 2.5)
assert(norm == 5 and result[2] == false)
check.tensor(result[1], { 1 }, { 1.5 })
check.tensor(result[3], { 1 }, { 2 })
check.tensor(a.grad, { 1 }, { 3 })
check.tensor(b.grad, { 1 }, { 4 })
assert(a.grad:version() == 0 and b.grad:version() == 0)
assert(clip_in_place({ a, b, skipped, a }, 2.5) == norm)
equal(a.grad, result[1])
equal(b.grad, result[3])
assert(a.grad == input[1] and b.grad == input[3])
assert(a.grad:version() == 1 and b.grad:version() == 1 and a:version() == 0)
assert(clip_in_place({ a, b }, 2.5) == 2.5 and a.grad:version() == 1)
assert(clip_in_place({ skipped }, 1) == 0 and skipped.grad == nil)
local empty, empty_norm = clipped({}, 0)
assert(#empty == 0 and empty_norm == 0)
local unchanged, unchanged_norm = clipped(result, 2.5)
assert(unchanged ~= result and unchanged[1] == result[1] and unchanged_norm == 2.5)
assert(clip_in_place({ a, b }, 0) == 2.5)
check.tensor(a.grad, { 1 }, { 0 })
check.tensor(b.grad, { 1 }, { 0 })

-- The norm and the scale must both have enough exponent range for FP32 gradients.
local huge = tensor({ 3e38, 3e38 })
local reduced, large_norm = clipped({ huge }, 1e-10)
assert(large_norm > 3.4e38 and large_norm < math.huge)
check.tensor(reduced[1], { 2 }, { 1e-10 / math.sqrt(2), 1e-10 / math.sqrt(2) }, 1e-17)
local extreme, extreme_norm = clipped({ tensor({ 1e20 }) }, 1, 3)
assert(math.abs(extreme_norm - 1e20) / 1e20 < 1e-6)
check.tensor(extreme[1], { 1 }, { 1 }, 1e-6)
check.fails("non-finite gradient norm", function() clipped({ tensor({ 0 / 0 }) }, 1, math.huge) end)
local tiny = tensor({ 1e-25 })
local limited, tiny_norm = clipped({ tiny }, 5e-26)
assert(tiny_norm > 0)
check.tensor(limited[1], { 1 }, { 5e-26 }, 1e-32)
local many = sm.ones({ 4097 }, { device = device })
local multiple_blocks, wide_norm = clipped({ many, tensor({ 2 }) }, 1)
assert(wide_norm == math.sqrt(4101))
assert(math.abs(multiple_blocks[1]:get(4097) - 1 / wide_norm) < 1e-8)

local base = tensor({ -9, -8, 3, 4, 0, 0, 7, 9 }, { 4, 2 })
local strided = base:slice(1, 2, 3):transpose(1, 2)
local strided_weight = sm.zeros({ 2, 2 }, { device = device })
strided_weight.grad = strided
local rank_nine = tensor({ 3, 4, 0, 0 }, { 2, 2, 1, 1, 1, 1, 1, 1, 1 }):transpose(1, 2)
local high_rank, high_norm = clipped({ rank_nine }, 2.5)
assert(high_norm == 5)
check.tensor(high_rank[1], { 2, 2, 1, 1, 1, 1, 1, 1, 1 }, { 1.5, 0, 2, 0 })
local view_result, view_norm = clipped({ strided }, 2.5)
assert(view_norm == 5)
assert(clip_in_place({ strided_weight }, 2.5) == view_norm)
equal(strided, view_result[1])
assert(base:get(1, 1) == -9 and base:get(4, 2) == 9)

a.grad, b.grad = tensor({ 3 }), tensor({ math.huge })
check.fails("non-finite gradient norm", function() clip_in_place({ a, b }, 1) end)
check.fails("non-finite gradient norm", function() clipped({ tensor({ 0 / 0 }) }, 1) end)
assert(a.grad:get(1) == 3 and a.grad:version() == 0)
b.grad = a.grad
check.fails("separate parameter and gradient storage", function() clip_in_place({ a, b }, 1) end)
b.grad = a
check.fails("separate parameter and gradient storage", function() clip_in_place({ a, b }, 1) end)
assert(a:get(1) == 7 and a.grad:get(1) == 3)
check.fails("max_norm", function() clipped({ a.grad }, -1) end)
check.fails("dense array", function() clipped({ [2] = a.grad }, 1) end)

local p, q = tensor({ 2, -1 }):requires_grad_(), tensor({ 3 }):requires_grad_()
local rp, rq = tensor({ 2, -1 }):requires_grad_(), tensor({ 3 }):requires_grad_()
local function optimizer(x, y)
    return sm.optim.AdamW({ { params = { x } }, { params = { y }, lr = 0.02 } }, { lr = 0.01 })
end
local first, second = optimizer(p, q), optimizer(rp, rq)
local sentinel = tensor({ 29, 29 })
rp.grad = sentinel
local function loss(x, y) return (x * x):sum() + y:sum() end
for update = 1, 3 do
    first:zero_grad()
    for _ = 1, 2 do (loss(p, q) / 2):backward() end
    local gradients = { sm.grad(loss)(rp, rq) }
    local explicit, expected_norm = clipped(gradients, 0.8)
    assert(clip_in_place(first:parameters(), 0.8) == expected_norm)
    first:step(0.03)
    second:step_with_grads(explicit, 0.03)
    equal(p, rp)
    equal(q, rq)
    assert(rp.grad == sentinel and rq.grad == nil)
    local states, reference = first:state_dict().states, second:state_dict().states
    for index, state in ipairs(states) do
        assert(state.step == update and state.step == reference[index].step)
        equal(state.first, reference[index].first)
        equal(state.second, reference[index].second)
    end
end

local x, y = tensor({ 2 }), tensor({ 4 })
local explicit = sm.optim.SGD({ x, y }, { lr = 0.1 })
check.fails("gradient count", function() explicit:step_with_grads({ tensor({ 5 }) }) end)
check.fails("gradient shape", function() explicit:step_with_grads({ tensor({ 5 }), tensor({ 1, 2 }) }) end)
check.fails("share updated parameter storage", function() explicit:step_with_grads({ tensor({ 5 }), x }) end)
assert(x:version() == 0 and y:version() == 0)
explicit:step_with_grads({ tensor({ 5 }), false })
check.tensor(x, { 1 }, { 1.5 })
check.tensor(y, { 1 }, { 4 })

do
    local parameter = sm.tensor({ 1, 2 }, { 2 }, { device = device, dtype = "bfloat16" }):requires_grad_()
    local gradient = sm.tensor({ 3, 4 }, { 2 }, { device = device })
    parameter.grad = gradient
    local norm = sm.optim.clip_grad_norm_({ parameter }, 2.5)
    assert(norm == 5 and gradient:get(1) == 1.5 and gradient:get(2) == 2)
end
do
    local p1 = tensor({ 1, 2, 3 }):requires_grad_()
    local p2 = tensor({ 4, 5 }):requires_grad_()
    local g1 = tensor({ -3, 0.25, 4 })
    local g2 = sm.tensor({ 2, -5 }, { 2 }, { device = device })
    p1.grad, p2.grad = g1, g2
    local version_before = g1:version()
    sm.optim.clip_grad_value_({ p1, p2 }, 1.5)
    check.tensor(g1, { 3 }, { -1.5, 0.25, 1.5 })
    check.tensor(g2, { 2 }, { 1.5, -1.5 })
    assert(g1:version() == version_before + 1 and g2:version() == 1)
    local base = tensor({ -9, -9, 3, -4 })
    local view = base:slice(1, 2, 4)
    p1.grad = view
    sm.optim.clip_grad_value_({ p1 }, 2)
    check.tensor(base, { 4 }, { -9, -2, 2, -2 })
    local padded = sm.zeros({ 3 }, { device = device })
    local bf = sm.tensor({ 1, 2 }, { 2 }, { device = device, dtype = "bfloat16" }):requires_grad_()
    local bf_grad = tensor({ 3, -4 })
    bf.grad = bf_grad
    sm.optim.clip_grad_value_({ bf }, 2)
    check.tensor(bf_grad, { 2 }, { 2, -2 })
    local bad = tensor({ 1 }):requires_grad_()
    bad.grad = tensor({ 1 })
    check.fails("separate parameter and gradient storage", function()
        bad.grad = bad
        sm.optim.clip_grad_value_({ bad }, 1)
    end)
    check.fails("max_norm", function() sm.optim.clip_grad_value_({ p1 }, -1) end)
    check.fails("parameters must be", function() sm.optim.clip_grad_value_({ sm.indices({ 1 }) }, 1) end)
    local in_grad = tensor({ -3, 0.25, 4 })
    local in_grad2 = tensor({ 2, -5 })
    local clipped_values = sm.optim.clip_by_global_value({ in_grad, false, in_grad2 }, 1.5)
    check.tensor(clipped_values[1], { 3 }, { -1.5, 0.25, 1.5 })
    assert(clipped_values[2] == false)
    check.tensor(clipped_values[3], { 2 }, { 1.5, -1.5 })
    check.tensor(in_grad, { 3 }, { -3, 0.25, 4 })
    assert(clipped_values[1] ~= in_grad and in_grad:version() == 0)
end
do
    local p1 = tensor({ 1 }):requires_grad_()
    local p2 = tensor({ 2 }):requires_grad_()
    local g1, g2 = tensor({ -3 }), tensor({ 4 })
    p1.grad, p2.grad = g1, g2
    assert(sm.optim.grad_norm({ p1, p2 }, 1) == 7)
    assert(sm.optim.grad_norm({ p1, p2 }, math.huge) == 4)
    assert(math.abs(sm.optim.grad_norm({ p1, p2 }, 3) - (27 + 64) ^ (1 / 3)) < 1e-10)
    local clipped_p, norm_p = sm.optim.clip_by_global_norm({ g1, g2 }, 3.5, 1)
    assert(norm_p == 7)
    check.tensor(clipped_p[1], { 1 }, { -1.5 })
    check.tensor(clipped_p[2], { 1 }, { 2 })
    check.tensor(g1, { 1 }, { -3 })
    local max_norm = sm.optim.clip_grad_norm_({ p1, p2 }, 2, math.huge)
    assert(max_norm == 4)
    check.tensor(g1, { 1 }, { -1.5 })
    check.tensor(g2, { 1 }, { 2 })
    check.fails("norm_type must be positive finite or math.huge", function()
        sm.optim.grad_norm({ p1 }, 0)
    end)
    check.fails("norm_type must be positive finite or math.huge", function()
        sm.optim.grad_norm({ p1 }, -1)
    end)
    check.fails("norm_type must be positive finite or math.huge", function()
        sm.optim.clip_grad_norm_({ p1 }, 1, 0 / 0)
    end)
end
do
    local function double(values, shape)
        return sm.tensor(values, shape or { #values }, { device = device, dtype = "float64" })
    end
    local p = double({ 1, 2 }):requires_grad_()
    p.grad = double({ 6, 8 })
    assert(math.abs(sm.optim.grad_norm({ p }) - 10) < 1e-12)
    local norm = sm.optim.clip_grad_norm_({ p }, 2.5)
    assert(math.abs(norm - 10) < 1e-12 and p.grad:dtype() == "float64")
    check.tensor(p.grad, { 2 }, { 1.5, 2 }, 1e-12)
    local intact = double({ 6, 8 })
    local scaled, scaled_norm = sm.optim.clip_by_global_norm({ intact }, 2.5)
    assert(math.abs(scaled_norm - 10) < 1e-12 and scaled[1]:dtype() == "float64")
    check.tensor(scaled[1], { 2 }, { 1.5, 2 }, 1e-12)
    check.tensor(intact, { 2 }, { 6, 8 })
    sm.optim.clip_grad_value_({ p }, 1.75)
    check.tensor(p.grad, { 2 }, { 1.5, 1.75 })
    p.grad = double({ -6, 8, 0.5 })
    local values = sm.optim.clip_by_global_value({ p.grad }, 2)[1]
    assert(values:dtype() == "float64")
    check.tensor(values, { 3 }, { -2, 2, 0.5 })
    local huge = double({ 1e100 })
    local huge_parameter = double({ 1 }):requires_grad_()
    huge_parameter.grad = huge
    assert(math.abs(sm.optim.grad_norm({ huge_parameter }) - 1e100) / 1e100 < 1e-12)
    local huge_scaled = sm.optim.clip_by_global_norm({ huge }, 1)[1]
    check.tensor(huge_scaled, { 1 }, { 1 }, 1e-12)
    sm.optim.zero_grad({ p })
    assert(p.grad == nil)
    local mismatch = double({ 1 }):requires_grad_()
    mismatch.grad = tensor({ 1 })
    check.fails("gradient dtype must match its parameter for float64", function()
        sm.optim.clip_grad_norm_({ mismatch }, 1)
    end)
end
print("PASS " .. device .. " global gradient clipping (including L1/Lp/Linf), explicit optimizer updates")print("PASS " .. device .. " global gradient clipping and explicit optimizer updates")
