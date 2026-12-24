-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device, dtype = "float32" }
local function tensor(values, shape)
    return sm.tensor(values, shape, options)
end
local function finite_max(value)
    return value:abs():max():get()
end
local function close(actual, expected, tolerance)
    assert((actual - expected):abs():max():get() <= (tolerance or 1e-5), "unexpected stress-test gradient")
end

-- Positive controls for the view/custom/JIT paths used below.
do
    local base = tensor({ 1, 2, 3, 4 }, { 2, 2 })
    local x = base:transpose(1, 2):requires_grad_()
    local w = tensor({ 5, 6, 7, 8 }, { 2, 2 }):requires_grad_()
    local y = x * w
    y:sum():backward()
    close(x.grad, tensor({ 5, 6, 7, 8 }, { 2, 2 }))
    close(w.grad, base:transpose(1, 2))

    local jit_mul = sm.jit(function(a, b) return a * b end)
    local a = tensor({ 1, 2, 3, 4 }, { 2, 2 }):requires_grad_()
    local b = tensor({ 5, 6, 7, 8 }, { 2, 2 }):requires_grad_()
    jit_mul(a, b):sum():backward()
    close(a.grad, b)
    close(b.grad, a)

    local cg_base = tensor({ 1, 2, 3, 4 }, { 2, 2 })
    local cg_input = cg_base:transpose(1, 2):requires_grad_()
    local cg = sm.custom_gradient(function(value)
        return value * value, { input = value:transpose(1, 2) }
    end, function(saved, dy)
        return 2 * saved.input:transpose(1, 2) * dy
    end)
    cg(cg_input):sum():backward()
    close(cg_input.grad, cg_base:transpose(1, 2) * 2)
end

local function expect_stale(label, run)
    local x = tensor({ 1, 2, 3, 4 }, { 2, 2 })
    local w = tensor({ 5, 6, 7, 8 }, { 2, 2 })
    local xr = x:requires_grad_()
    local wr = w:requires_grad_()
    local output = run(xr, wr, x, w)
    sm.no_grad(function()
        x:set_(99, 1, 1)
    end)
    check.fails(label, function() output:sum():backward() end)
    assert(xr.grad == nil and wr.grad == nil, "failed stress backward wrote leaf gradients")
end

-- Native saved inputs: mutation through a base view or a sibling alias.
expect_stale("mul saved input 1 was modified in place", function(x, w)
    return x:transpose(1, 2) * w
end)
expect_stale("div saved input 1 was modified in place", function(x, w)
    return x:transpose(1, 2) / (w + 1)
end)

-- JIT replay builds an ordinary eager graph, so saved-view versioning still applies.
do
    local f = sm.jit(function(a, b) return a * b end)
    expect_stale("mul saved input 1 was modified in place", function(x, w)
        return f(x:transpose(1, 2), w)
    end)
end

-- Custom-gradient saved views and protected aliases.
do
    local cg = sm.custom_gradient(function(value)
        return value * value, { input = value:transpose(1, 2) }
    end, function(saved, dy)
        return 2 * saved.input:transpose(1, 2) * dy
    end)
    expect_stale("custom_gradient saved value input was modified in place", function(x)
        return cg(x)
    end)

    local alias_base = tensor({ 1, 2, 3, 4 }, { 2, 2 })
    local alias = alias_base:transpose(1, 2)
    local x = tensor({ 1, 2, 3, 4 }, { 2, 2 }):requires_grad_()
    local protected = sm.custom_gradient(function(value)
        return value * value, { base = alias_base }
    end, function(saved, dy)
        -- The alias shares the saved buffer; protection must cover the base too.
        sm.no_grad(function() alias:set_(9, 1, 1) end)
        return 2 * saved.base * dy
    end)
    local output = protected(x)
    check.fails("cannot modify its inputs or saved tensors", function() output:sum():backward() end)
    assert(x.grad == nil, "failed protected custom backward wrote a gradient")
end

-- Higher-order reverse: a saved primal mutated during the outer forward must fail.
do
    local x = sm.tensor({ 2 }, {}, { device = device, dtype = "float64" })
    local first = sm.grad(function(value)
        return (value * value * value):sum()
    end)
    local outer = sm.grad(function(value)
        local gradient = first(value)
        sm.no_grad(function() value:set_(5) end)
        return gradient:sum()
    end)
    check.fails("mul saved input 2 was modified in place", function() outer(x) end)
end

-- Custom JVP saved views are protected against mutations from aliases.
do
    local x = tensor({ 1, 2, 3, 4 }, { 2, 2 })
    local alias = x:transpose(1, 2)
    local direction = tensor({ 0.1, 0.2, 0.3, 0.4 }, { 2, 2 })
    local cg = sm.custom_gradient(function(value)
        return value * value, { input = value:transpose(1, 2) }
    end, function(saved, dy)
        return 2 * saved.input:transpose(1, 2) * dy
    end, function(saved, _, tangent)
        -- Alias buffer belongs to a protected primal/saved input.
        sm.no_grad(function() alias:set_(9, 1, 1) end)
        return 2 * saved.input * tangent
    end)
    check.fails("cannot modify its inputs or saved tensors", function()
        sm.jvp(cg, { x }, { direction })
    end)
end

-- CPU fused normalizations, GELU, softmax, and cross-entropy preserve input versions.
if device == "cpu" then
    local function stale_cpu(label, forward, shape)
        local values = {}
        for index = 1, shape[1] * shape[2] do values[index] = ((index * 13) % 17 - 8) / 9 end
        local input = tensor(values, shape):requires_grad_()
        local output = forward(input)
        sm.no_grad(function() input:set_(99, 1, 1) end)
        check.fails(label .. " saved input 1 was modified in place", function() output:sum():backward() end)
        assert(input.grad == nil, "failed fused backward wrote a gradient")
    end
    stale_cpu("layer_norm_cpu_rows", function(value)
        return sm.nn.LayerNorm(8, 1e-3, "cpu")(value)
    end, { 2, 8 })
    stale_cpu("rms_norm_cpu_rows", function(value)
        return sm.nn.RMSNorm(8, { device = "cpu" })(value)
    end, { 2, 8 })
    stale_cpu("gelu_tanh_cpu", function(value) return sm.nn.gelu(value) end, { 2, 8 })
    stale_cpu("softmax", function(value) return sm.nn.softmax(value, 2) end, { 2, 8 })
    stale_cpu("log_softmax_cpu", function(value) return sm.nn.log_softmax(value, 2) end, { 2, 8 })
    local logit_values = {}
    for index = 1, 32 do logit_values[index] = ((index * 13 + 5) % 17 - 8) / 9 end
    local logits = tensor(logit_values, { 2, 16 }):requires_grad_()
    local labels = sm.indices({ 2, 1 }, { 2 })
    local loss = sm.nn.cross_entropy(logits, labels)
    sm.no_grad(function() logits:set_(9, 1, 1) end)
    check.fails("cross_entropy_rows saved input 1 was modified in place", function() loss:backward() end)
    assert(logits.grad == nil, "failed cross-entropy backward wrote a gradient")
end

-- CUDA fused kernels preserve saved-input/output versions and leaf-gradient atomicity.
if device == "cuda" then
    local function stale_cuda(label, forward, shape)
        local values = {}
        for index = 1, shape[1] * shape[2] do values[index] = ((index * 13) % 17 - 8) / 9 end
        local input = tensor(values, shape):requires_grad_()
        local output = forward(input)
        sm.no_grad(function() input:set_(99, 1, 1) end)
        check.fails(label .. " saved input 1 was modified in place", function() output:sum():backward() end)
        assert(input.grad == nil, "failed fused CUDA backward wrote a gradient")
    end
    stale_cuda("gelu_tanh", function(value) return sm.nn.gelu(value) end, { 2, 8 })
    stale_cuda("rms_norm_cuda_rows", function(value)
        local layer = sm.nn.RMSNorm(8, { device = "cuda" })
        return layer(value)
    end, { 2, 8 })
    stale_cuda("layer_norm_affine_cuda_rows", function(value)
        local layer = sm.nn.LayerNorm(8, 1e-3, "cuda")
        return layer(value)
    end, { 2, 8 })
    do
        local values = {}
        for index = 1, 16 do values[index] = ((index * 11) % 19 - 9) / 8 end
        local input = tensor(values, { 2, 8 }):requires_grad_()
        local layer = sm.nn.LayerNorm(8, 1e-3, "cuda")
        local output = layer(input)
        sm.no_grad(function() layer.weight:set_(77, 1) end)
        check.fails("layer_norm_affine_cuda_rows saved input 2 was modified in place", function()
            output:sum():backward()
        end)
        assert(input.grad == nil and layer.weight.grad == nil and layer.bias.grad == nil,
            "failed LayerNorm fused backward wrote a gradient")

        local rms_input = tensor(values, { 2, 8 }):requires_grad_()
        local rms_layer = sm.nn.RMSNorm(8, { device = "cuda" })
        local rms_output = rms_layer(rms_input)
        sm.no_grad(function() rms_layer.weight:set_(77, 1) end)
        check.fails("rms_norm_cuda_rows saved input 2 was modified in place", function()
            rms_output:sum():backward()
        end)
        assert(rms_input.grad == nil and rms_layer.weight.grad == nil,
            "failed RMSNorm fused backward wrote a gradient")

        local log_input = tensor(values, { 2, 8 }):requires_grad_()
        local log_output = sm.nn.log_softmax(log_input, 2)
        sm.no_grad(function() log_output:set_(99, 1, 1) end)
        check.fails("log_softmax_cuda saved output was modified in place", function()
            log_output:sum():backward()
        end)
        assert(log_input.grad == nil, "failed log_softmax backward wrote a gradient")
    end
end

-- Remat saved input versioning.
do
    local x = tensor({ 1, 2, 3, 4 }, { 2, 2 }):requires_grad_()
    local remat = sm.remat(function(value) return value * value end)
    local output = remat(x)
    sm.no_grad(function() x:set_(9, 1, 1) end)
    check.fails("remat saved input 1 was modified in place", function() output:sum():backward() end)
    assert(x.grad == nil, "failed remat backward wrote a gradient")
end

print("PASS " .. device .. " saved-version stress for views, JIT, custom backward/JVP, higher-order, and remat")
