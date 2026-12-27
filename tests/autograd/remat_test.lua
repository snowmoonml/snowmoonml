-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = assert(arg[1], "expected cpu or cuda")
local function sample(shape, phase)
    local count, values = 1, {}
    for _, extent in ipairs(shape) do count = count * extent end
    for i = 1, count do values[i] = math.sin(i + phase) end
    return sm.tensor(values, shape, { device = device })
end

local function close(a, b, tolerance)
    if a:dtype() ~= "float32" then a = a:cast("float32") end
    if b:dtype() ~= "float32" then b = b:cast("float32") end
    assert((a - b):abs():max():get() <= tolerance, "remat result or gradient differs")
end

local x = sample({ 8, 8 }, 0):requires_grad_()
local weight = sample({ 4, 8 }, 1):requires_grad_()
local bias = sample({ 4 }, 2):requires_grad_()
local seed, key = 91, sm.random.key(321)
local function region(input, w, random_key, unused, dropout_seed)
    assert(unused == nil)
    local values = input + sm.rand(input:shape(), random_key, { device = input:device() })
    return sm.nn.dropout(values:matmul(w:transpose(1, 2)), 0.2, dropout_seed)
end
local remat = sm.remat(region)
local baseline = region(x, weight, key, nil, seed)
local gradient = sample({ 8, 4 }, 3)
baseline:backward(gradient)
local dx, dw = x.grad, weight.grad
x:zero_grad()
weight:zero_grad()
local result = remat(x, weight, key, nil, seed)
close(result, baseline, 0)
result:backward(gradient, { retain_graph = true })
close(x.grad, dx, 0)
close(weight.grad, dw, 0)
result:backward(gradient)
close(x.grad, dx * 2, 0)
close(weight.grad, dw * 2, 0)
check.fails("already consumed", function() result:backward(gradient) end)

local repeated = sm.remat(function(a, b) return (a * b):sum() end)
local normal = sm.grad(function(v) return (v * v):sum() end)(x)
close(sm.grad(function(v) return repeated(v, v) end)(x), normal, 0)
local transposed = sm.remat(function(v) return v:transpose(1, 2) end)
local view_seed = sample({ 8, 8 }, 4)
local view_grad = sm.grad(function(v) return (transposed(v) * view_seed):sum() end)(x)
close(view_grad, view_seed:transpose(1, 2), 0)
local unchanged = x.grad
check.fails("captured gradient tensors", function() sm.remat(function(v) return v + x end)(x) end)
check.fails("captured gradient tensors", function()
    sm.remat(function(v) return v * x:get(1, 1) end)(x)
end)
check.fails("in-place tensor writes", function()
    sm.remat(function(v) return v:transpose(1, 2):add_(1) end)(x)
end)
local generator = sm.random.generator(99)
local before = generator:state_dict().block_low
check.fails("mutable random generator", function()
    sm.remat(function(v) return v + sm.rand(v:shape(), generator, { device = device }) end)(x)
end)
assert(generator:state_dict().block_low == before and x.grad == unchanged)
local original = remat(x, weight, key, nil, seed)
sm.no_grad(weight.set_, weight, 2, 1, 1)
check.fails("remat saved input 2 was modified in place", function() original:backward(gradient) end)
assert(x.grad == unchanged)
local reshape = false
local stale = sm.remat(function(v) return reshape and v:reshape({ 64 }) or v * 1 end)(x)
reshape = true
check.fails("different tensor metadata", function() stale:sum():backward() end)
assert(x.grad == unchanged)

local function project(recompute)
    x:zero_grad()
    weight:zero_grad()
    bias:zero_grad()
    local output
    if recompute then output = sm.nn.gelu_linear(x, weight, bias)
    else output = sm.nn.gelu(x, "none"):matmul(weight:transpose(1, 2)) + bias end
    output:backward(gradient)
    return output, x.grad, weight.grad, bias.grad
end
local a, ax, aw, ab = project(false)
local b, bx, bw, bb = project(true)
close(a, b, 0)
close(ax, bx, 2e-6)
close(aw, bw, 2e-6)
close(ab, bb, 0)

local report = {}
sm.remat_scope({ mode = "auto", min_bytes = 1024, report = report }, project, true)
assert(report.gelu == nil)
sm.remat_scope({ mode = "auto", min_bytes = 0, report = report }, function()
    project(true)
    sm.remat_scope("off", project, true)
    project(true)
end)
assert(report.gelu == 2)

do
    local q = sample({ 1, 2, 4, 3 }, 11):requires_grad_()
    local k = sample({ 1, 2, 4, 3 }, 12):requires_grad_()
    local v = sample({ 1, 2, 4, 3 }, 13):requires_grad_()
    local mask = sm.tensor({ 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, { 1, 1, 4, 4 },
        { device = device })
    local bias = sample({ 1, 2, 4, 4 }, 14):requires_grad_()
    local function forward()
        return sm.nn.scaled_dot_product_attention(q, k, v, {
            causal = true, attention_mask = mask, bias = bias, scale = 0.5,
        })
    end
    local eager = forward()
    local gradient_seed = sample({ 1, 2, 4, 3 }, 15)
    eager:backward(gradient_seed)
    local qg, kg, vg, bg = q.grad:clone(), k.grad:clone(), v.grad:clone(), bias.grad:clone()
    for _, value in ipairs({ q, k, v, bias }) do value:zero_grad() end
    local report = {}
    local replayed = sm.remat_scope({ mode = "attention", report = report }, forward)
    close(replayed, eager, 1e-10)
    replayed:backward(gradient_seed)
    close(q.grad, qg, 1e-10)
    close(k.grad, kg, 1e-10)
    close(v.grad, vg, 1e-10)
    close(bias.grad, bg, 1e-10)
    assert(report.attention == 1, "explicit attention remat should report one replay")
    for _, value in ipairs({ q, k, v, bias }) do value:zero_grad() end
    local auto_report = {}
    sm.remat_scope({ mode = "auto", min_bytes = 2^53 - 1, report = auto_report }, forward)
    assert(auto_report.attention == nil)
    sm.remat_scope({ mode = "auto", min_bytes = 0, report = auto_report }, forward)
    assert(auto_report.attention == 1)
    local off_report = {}
    sm.remat_scope({ mode = "off", report = off_report }, forward)
    assert(off_report.attention == nil)
    local no_grad_report = {}
    sm.no_grad(function()
        sm.remat_scope({ mode = "attention", report = no_grad_report }, forward)
    end)
    assert(no_grad_report.attention == nil)
end

if device == "cuda" then
    local layer = sm.nn.LayerNorm(192, nil, device, false)
    local rows = sample({ 4, 192 }, 1):requires_grad_()
    local norm = layer(rows)
    norm:sum():backward()
    local dn = rows.grad
    rows:zero_grad()
    local automatic = sm.remat_scope({ mode = "auto", min_bytes = 0, report = report }, layer.forward, layer, rows)
    close(automatic, norm, 0)
    automatic:sum():backward()
    close(rows.grad, dn, 2e-6)
    assert(report.layer_norm == 1)
    rows:zero_grad()
    local explicit = sm.remat_scope("layer_norm", layer.forward, layer, rows)
    close(explicit, norm, 0)
    explicit:sum():backward()
    close(rows.grad, dn, 2e-6)

    local rms = sm.nn.RMSNorm(192, { device = device })
    local rms_rows = sample({ 4, 192 }, 6):requires_grad_()
    local rms_norm = rms(rms_rows)
    rms_norm:sum():backward()
    local rms_dn, rms_dw = rms_rows.grad:clone(), rms.weight.grad:clone()
    rms_rows:zero_grad()
    rms.weight:zero_grad()
    local rms_report = {}
    local rms_automatic = sm.remat_scope({ mode = "auto", min_bytes = 0, report = rms_report },
        rms.forward, rms, rms_rows)
    close(rms_automatic, rms_norm, 2e-6)
    rms_automatic:sum():backward()
    close(rms_rows.grad, rms_dn, 2e-6)
    close(rms.weight.grad, rms_dw, 2e-6)
    assert(rms_report.rms_norm == 1)
    rms_rows:zero_grad()
    rms.weight:zero_grad()
    local rms_explicit = sm.remat_scope("rms_norm", rms.forward, rms, rms_rows)
    close(rms_explicit, rms_norm, 2e-6)
    rms_explicit:sum():backward()
    close(rms_rows.grad, rms_dn, 2e-6)
    close(rms.weight.grad, rms_dw, 2e-6)
    rms_rows:zero_grad()
    rms.weight:zero_grad()
    local rms_off_report = {}
    local rms_off = sm.remat_scope({ mode = "off", report = rms_off_report }, rms.forward, rms, rms_rows)
    close(rms_off, rms_norm, 2e-6)
    assert(rms_off_report.rms_norm == nil)

    local softmax_input = sample({ 4, 192 }, 9):requires_grad_()
    local softmax_value = sm.nn.softmax(softmax_input, 2)
    softmax_value:sum():backward()
    local softmax_gradient = softmax_input.grad:clone()
    softmax_input:zero_grad()
    local softmax_report = {}
    local softmax_auto = sm.remat_scope({ mode = "auto", min_bytes = 0, report = softmax_report },
        sm.nn.softmax, softmax_input, 2)
    close(softmax_auto, softmax_value, 0)
    softmax_auto:sum():backward()
    close(softmax_input.grad, softmax_gradient, 2e-6)
    assert(softmax_report.softmax == 1)
    softmax_input:zero_grad()
    local softmax_explicit = sm.remat_scope("softmax", sm.nn.log_softmax, softmax_input, 2)
    close(softmax_explicit, sm.nn.log_softmax(softmax_input, 2), 0)
    softmax_explicit:sum():backward()
    softmax_input:zero_grad()
    local softmax_off_report = {}
    local softmax_off = sm.remat_scope({ mode = "off", report = softmax_off_report },
        sm.nn.softmax, softmax_input, 2)
    close(softmax_off, softmax_value, 0)
    assert(softmax_off_report.softmax == nil)

    local group = sm.nn.GroupNorm(4, { groups = 2, device = device })
    local group_input = sample({ 2, 8, 4 }, 15):requires_grad_()
    local group_value = group(group_input)
    group_value:sum():backward()
    local group_gradient = group_input.grad:clone()
    local group_weight_gradient = group.weight.grad:clone()
    group_input:zero_grad()
    group.weight:zero_grad()
    group.bias:zero_grad()
    local group_report = {}
    local group_replay = sm.remat_scope({ mode = "auto", min_bytes = 0, report = group_report },
        group.forward, group, group_input)
    close(group_replay, group_value, 2e-6)
    group_replay:sum():backward()
    close(group_input.grad, group_gradient, 2e-6)
    close(group.weight.grad, group_weight_gradient, 2e-6)
    assert(group_report.group_norm == 1)
    group_input:zero_grad()
    group.weight:zero_grad()
    group.bias:zero_grad()
    local group_off_report = {}
    local group_off = sm.remat_scope({ mode = "off", report = group_off_report },
        group.forward, group, group_input)
    close(group_off, group_value, 2e-6)
    assert(group_off_report.group_norm == nil)

    local norm_input = sample({ 2, 8 }, 18):requires_grad_()
    local norm_options = { axis = 2, p = 2, epsilon = 1e-6 }
    local norm_value = sm.nn.functional.normalize(norm_input, norm_options)
    norm_value:sum():backward()
    local norm_gradient = norm_input.grad:clone()
    norm_input:zero_grad()
    local norm_report = {}
    local norm_replay = sm.remat_scope({ mode = "auto", min_bytes = 0, report = norm_report },
        sm.nn.functional.normalize, norm_input, norm_options)
    close(norm_replay, norm_value, 0)
    norm_replay:sum():backward()
    close(norm_input.grad, norm_gradient, 2e-6)
    assert(norm_report.normalize == 1)
    norm_input:zero_grad()
    local norm_off_report = {}
    local norm_off = sm.remat_scope({ mode = "off", report = norm_off_report },
        sm.nn.functional.normalize, norm_input, norm_options)
    close(norm_off, norm_value, 0)
    assert(norm_off_report.normalize == nil)

    local q_sm = sample({ 1, 2, 4, 4 }, 11):requires_grad_()
    local k_sm = sample({ 1, 1, 4, 4 }, 12)
    local v_sm = sample({ 1, 1, 4, 4 }, 13)
    local mask_sm = sample({ 1, 1, 4, 4 }, 14)
    local attention_value = sm.nn.scaled_dot_product_attention(q_sm, k_sm, v_sm, { attention_mask = mask_sm })
    attention_value:sum():backward()
    local attention_grad = q_sm.grad:clone()
    q_sm:zero_grad()
    local attention_report = {}
    local attention_replay = sm.remat_scope({ mode = "softmax", report = attention_report },
        sm.nn.scaled_dot_product_attention, q_sm, k_sm, v_sm, { attention_mask = mask_sm })
    close(attention_replay, attention_value, 2e-6)
    attention_replay:sum():backward()
    close(q_sm.grad, attention_grad, 2e-6)
    assert(attention_report.softmax == 1)

    if require("snowmoon.backend.cuda.matmul").supports_fast_bfloat16() then
        local replay_gelu = sm.remat(function(v)
            local value = sm.nn.gelu(v, "none")
            assert(value:dtype() == "bfloat16")
            return value
        end)
        local function differentiate(fn)
            x:zero_grad()
            sm.autocast("bfloat16", fn, x):backward(x:cast("float32"))
            return x.grad
        end
        local expected = differentiate(function(v) return sm.nn.gelu(v, "none") end)
        close(expected, differentiate(replay_gelu), 0)
    end
end
-- Higher-order reverse mode through explicit remat matches the ordinary graph.
local higher_point = sm.tensor({ 1.2, -0.7, 2.5, 0.3 }, { 2, 2 }, { device = device, dtype = "float64" })
local higher_weight = sm.tensor({ 0.2, -0.5, 0.7, 1.1 }, { 2, 2 }, { device = device, dtype = "float64" })
local higher_region = sm.remat(function(a) return (a * a + a):tanh() end)
local higher_normal = function(a) return (a * a + a):tanh() end
local function second_hvp(fn)
    return sm.grad(function(a)
        return (sm.grad(function(b)
            return (fn(b) * higher_weight):sum()
        end)(a) * higher_weight):sum()
    end)(higher_point)
end
close(second_hvp(higher_region), second_hvp(higher_normal), 0)

-- Forward-mode differentiation through explicit and automatic remat.
do
    local function same_shape(left, right)
        if #left ~= #right then return false end
        for axis = 1, #left do if left[axis] ~= right[axis] then return false end end
        return true
    end
    local function forward_close(actual, expected, tolerance, label)
        assert(actual and expected and same_shape(actual:shape(), expected:shape()),
            (label or "forward") .. " shape mismatch")
        assert(actual:dtype() == expected:dtype(), (label or "forward") .. " dtype mismatch")
        close(actual, expected, tolerance or 0)
    end
    local point = sm.tensor({ 1.2, -0.7, 2.5, 0.3 }, { 2, 2 }, { device = device, dtype = "float64" })
    local direction = sm.tensor({ 0.4, 0.8, -0.3, 0.5 }, { 2, 2 }, { device = device, dtype = "float64" })
    local weight = sm.tensor({ 0.3, -0.6, 0.9, 0.2 }, { 2, 2 }, { device = device, dtype = "float64" })
    local region_fn = function(a) return (a * a + a):tanh() end
    local remat_region = sm.remat(region_fn)
    local value, tangent = sm.jvp(remat_region, { point }, { direction })
    local expected_value, expected_tangent = sm.jvp(region_fn, { point }, { direction })
    forward_close(value, expected_value, 0, "explicit remat value")
    forward_close(tangent, expected_tangent, 0, "explicit remat tangent")
    local step = 1e-6
    local high, low = remat_region(point + step * direction), remat_region(point - step * direction)
    assert(((high - low) / (2 * step) - tangent):abs():max():get() < 1e-5)

    -- Multiple arguments, strides, broadcast and view results.
    local base = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, { device = device })
    local strided = base:transpose(1, 2):slice(1, 1, 3, 2)
    local strided_direction = sm.tensor({ 0.2, -0.1, 0.4, 0.3 }, { 2, 2 }, { device = device }):transpose(1, 2)
    local broadcast = sm.remat(function(a, b)
        return (a:expand({ 4, 2, 2 }) + b:reshape({ 4, 2, 1 })):transpose(1, 3)
    end)
    local bias = sm.tensor({ 0.5, -0.2, 0.1, 0.4, 0.3, -0.5, 0.2, 0.7 }, { 4, 2 }, { device = device })
    local bias_direction = sm.tensor({ -0.3, 0.2, 0.5, -0.1, 0.4, 0.1, -0.2, 0.6 }, { 4, 2 }, { device = device })
    local actual_value, actual_tangent = sm.jvp(broadcast, { strided, bias }, { strided_direction, bias_direction })
    local expected_broadcast = function(a, b)
        return (a:expand({ 4, 2, 2 }) + b:reshape({ 4, 2, 1 })):transpose(1, 3)
    end
    local expected_broadcast_value, expected_broadcast_tangent =
        sm.jvp(expected_broadcast, { strided, bias }, { strided_direction, bias_direction })
    forward_close(actual_value, expected_broadcast_value, 0, "strided remat value")
    forward_close(actual_tangent, expected_broadcast_tangent, 0, "strided remat tangent")
    local view_remat = sm.remat(function(a) return a:transpose(1, 2) end)
    local view_direction = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, { device = device })
    local _, view_tangent = sm.jvp(view_remat, { base }, { view_direction })
    forward_close(view_tangent, view_direction:transpose(1, 2), 0, "view remat tangent")

    -- Reverse of forward and forward of reverse stay composable.
    local _, hvp = sm.jvp(sm.grad(function(a) return (remat_region(a) * weight):sum() end),
        { point }, { direction })
    local _, hvp_expected = sm.jvp(sm.grad(function(a) return (region_fn(a) * weight):sum() end),
        { point }, { direction })
    forward_close(hvp, hvp_expected, 0, "remat jvp of grad")
    local scalar_remat = sm.remat(function(a) return (region_fn(a) * weight):sum() end)
    local scalar_normal = function(a) return (region_fn(a) * weight):sum() end
    local gradient, hv = sm.jvp(sm.grad(scalar_remat), { point }, { direction })
    local gradient_expected, hv_expected = sm.jvp(sm.grad(scalar_normal), { point }, { direction })
    forward_close(gradient, gradient_expected, 0, "remat grad value")
    forward_close(hv, hv_expected, 0, "remat grad tangent")
    local function reverse_of_forward(fn, direction_value)
        return sm.grad(function(a)
            local _, derivative = sm.jvp(fn, { a }, { direction_value })
            return derivative:sum()
        end)(point)
    end
    forward_close(reverse_of_forward(remat_region, direction),
        reverse_of_forward(region_fn, direction), 0, "remat reverse-of-forward primal")
    local function reverse_direction(fn, direction_value)
        return sm.grad(function(a_direction)
            local _, derivative = sm.jvp(fn, { point }, { a_direction })
            return derivative:sum()
        end)(direction_value)
    end
    forward_close(reverse_direction(remat_region, direction),
        reverse_direction(region_fn, direction), 0, "remat reverse-of-forward tangent")

    -- Guards remain consistent in forward mode.
    local tracked = sm.tensor({ 1, 2 }, { 2 }, { device = device }):requires_grad_()
    local adaptive = sm.tensor({ 1.2, -0.7 }, { 2 }, { device = device })
    local adaptive_direction = sm.tensor({ 0.4, 0.8 }, { 2 }, { device = device })
    local captured = sm.remat(function(a) return a + tracked end)
    check.fails("captured gradient tensors", function()
        sm.jvp(captured, { adaptive }, { adaptive_direction })
    end)
    local nested = sm.remat(function(a) return sm.remat(region_fn)(a) end)
    check.fails("nested remat", function() sm.jvp(nested, { point }, { direction }) end)
    check.fails("in-place tensor writes", function()
        sm.jvp(sm.remat(function(a) return a:transpose(1, 2):add_(1) end), { point }, { direction })
    end)
end

print("PASS " .. device .. " explicit remat, backward replay guards, higher-order fallback, forward-mode composition, selective GELU, and automatic region selection")

do
    -- Replay and nested-transform interactions raise explicit errors.
    local input = sm.tensor({ 1, 2 }, { 2 }, { device = device })
    local compiled = sm.jit(function(x) return x * 2 end)
    check.fails("calling sm.jit is unavailable in a remat region", function()
        sm.remat(function(x) return compiled(x) end)(input)
    end)
    local custom_op = sm.register_op("remat_test::double", {
        forward = { [device] = function(_, x) return x * 2 end },
    })
    check.fails("custom operator callbacks is unavailable in a remat region", function()
        sm.remat(function(x) return custom_op(x) end)(input)
    end)
    local custom = sm.custom_gradient(function(x) return x * x end, function(_, dy) return dy end)
    check.fails("custom_gradient callbacks is unavailable in a remat region", function()
        sm.remat(function(x) return custom(x) end)(input)
    end)
    check.fails("changing tensor gradient state is unavailable in a remat region", function()
        sm.remat(function(x)
            local y = x:requires_grad_()
            return y * y
        end)(input)
    end)
    check.fails("remat is unavailable inside sm.jit", function()
        sm.jit(function(x) return sm.remat(function(y) return y * 2 end)(x) end)(input)
    end)
    local vmap_input = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device })
    local mapped_remat = sm.vmap(function(x)
        return sm.remat(function(y) return y * 2 end)(x)
    end)(vmap_input)
    check.tensor(mapped_remat, { 2, 2 }, { 2, 4, 6, 8 })
    local mapped_gradient = sm.grad(function(v)
        return sm.vmap(function(row)
            return sm.remat(function(y) return (y * y):sum() end)(row)
        end)(v):sum()
    end)(vmap_input)
    check.tensor(mapped_gradient, { 2, 2 }, { 2, 4, 6, 8 })
    local mapped_scope = sm.vmap(function(x)
        return sm.remat_scope("off", function(y) return y + 1 end, x)
    end)(vmap_input)
    check.tensor(mapped_scope, { 2, 2 }, { 2, 3, 4, 5 })
    check.fails("remat expects one floating-point tensor result", function()
        sm.remat(function(x) return x, x end)(input)
    end)
    check.fails("remat expects one floating-point tensor result", function()
        sm.remat(function() return sm.indices({ 1, 2 }, { 2 }, { device = device }) end)()
    end)
    local direction = sm.tensor({ 0.5, -0.5 }, { 2 }, { device = device })
    local plain = sm.remat(function(x) return (x * x * x):sum() end)
    local value, zero_tangent = sm.jvp(plain, { input }, { false })
    assert(value:get() == 9 and zero_tangent:get() == 0)
    local function jvp_inside(x)
        local _, derivative = sm.jvp(function(y) return (y * y * y):sum() end, { x }, { direction })
        return derivative
    end
    local wrapped = sm.remat(jvp_inside)
    close(wrapped(input), jvp_inside(input), 0)
    close(sm.grad(wrapped)(input), sm.grad(jvp_inside)(input), 0)
end
