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
    stale_cpu("layer_norm_affine_cpu_rows", function(value)
        return sm.nn.LayerNorm(8, 1e-3, "cpu")(value)
    end, { 2, 8 })
    stale_cpu("layer_norm_weighted_cpu_rows", function(value)
        return sm.nn.LayerNorm(8, 1e-3, "cpu", false)(value)
    end, { 2, 8 })
    stale_cpu("layer_norm_cpu_rows", function(value)
        return require("snowmoon.ops.composites.layer_norm")(value, 2, 8, 1e-3)
    end, { 2, 8 })
    stale_cpu("rms_norm_cpu_rows", function(value)
        return sm.nn.rms_norm(value)
    end, { 2, 8 })
    stale_cpu("rms_norm_weighted_cpu_rows", function(value)
        return sm.nn.RMSNorm(8, { device = "cpu" })(value)
    end, { 2, 8 })
    do
        local values = {}
        for index = 1, 24 do values[index] = ((index * 13) % 17 - 8) / 9 end
        local input = tensor(values, { 2, 4, 3 }):requires_grad_()
        local weight = tensor({ 1, 1, 1, 1 }):requires_grad_()
        local bias = tensor({ 0, 0, 0, 0 }):requires_grad_()
        local output = sm.nn.group_norm(input, { groups = 2, axis = 2, weight = weight, bias = bias })
        sm.no_grad(function() input:set_(99, 1, 1, 1) end)
        check.fails("group_norm_affine_cpu_rows saved input 1 was modified in place", function()
            output:sum():backward()
        end)
        assert(input.grad == nil and weight.grad == nil and bias.grad == nil,
            "failed GroupNorm fused backward wrote a gradient")
    end
    do
        local batch_norm = sm.nn.BatchNorm(8, { device = "cpu" }):eval()
        stale_cpu("batch_norm_eval_cpu_rows", function(value) return batch_norm(value) end, { 2, 8 })
    end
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
    local bf_logits = tensor(logit_values, { 2, 16 }):cast("bfloat16"):requires_grad_()
    local bf_loss = sm.nn.cross_entropy(bf_logits, labels)
    sm.no_grad(function() bf_logits:set_(9, 1, 1) end)
    check.fails("cross_entropy_rows saved input 1 was modified in place", function() bf_loss:backward() end)
    assert(bf_logits.grad == nil, "failed BF16 CPU cross-entropy backward wrote a gradient")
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

        local weighted_input = tensor(values, { 2, 8 }):requires_grad_()
        local weighted = sm.nn.LayerNorm(8, 1e-3, "cuda", false)
        weighted:load_state_dict({ weight = tensor({ 0.3, 0.7, 1.1, -0.5, 0.2, 0.9, 1.3, -0.8 }, { 8 }) })
        local weighted_output = weighted(weighted_input)
        sm.no_grad(function() weighted_input:set_(99, 1, 1) end)
        check.fails("layer_norm_weighted_cuda_rows saved input 1 was modified in place", function()
            weighted_output:sum():backward()
        end)
        assert(weighted_input.grad == nil and weighted.weight.grad == nil,
            "failed weighted LayerNorm backwards wrote a gradient")

        local bf_activation = tensor(values, { 2, 8 }):cast("bfloat16"):requires_grad_()
        local activation_output
        sm.autocast({ activations = "bfloat16" }, function()
            activation_output = sm.nn.elu(bf_activation)
        end)
        sm.no_grad(function() bf_activation:set_(99, 1, 1) end)
        check.fails("activation_cuda_rows saved input 1 was modified in place", function()
            activation_output:cast("float32"):sum():backward()
        end)
        assert(bf_activation.grad == nil, "failed activation backward wrote a gradient")

        local group_input = tensor(values, { 2, 8 }):requires_grad_()
        local group_weight = tensor({ 0.5, 0.7, 0.9, 1.1, -0.3, 0.2, 0.4, 0.6 }, { 8 }):requires_grad_()
        local group_bias = tensor({ 0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8 }, { 8 }):requires_grad_()
        local group_output = sm.nn.group_norm(group_input, {
            groups = 2, weight = group_weight, bias = group_bias })
        sm.no_grad(function() group_input:set_(99, 1, 1) end)
        check.fails("group_norm_affine_cuda_rows saved input 1 was modified in place", function()
            group_output:sum():backward()
        end)
        assert(group_input.grad == nil and group_weight.grad == nil and group_bias.grad == nil,
            "failed CUDA GroupNorm backwards wrote a gradient")

        local training_input = tensor(values, { 2, 8 }):requires_grad_()
        local training = sm.nn.BatchNorm(8, { device = "cuda" }):train()
        sm.no_grad(function()
            training.weight:copy_(tensor({ 0.5, 0.7, 0.9, 1.1, -0.3, 0.2, 0.4, 0.6 }, { 8 }))
            training.bias:copy_(tensor({ 0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8 }, { 8 }))
        end)
        local training_output = training(training_input)
        sm.no_grad(function() training_input:set_(99, 1, 1) end)
        check.fails("batch_norm_train_cuda_rows saved input 1 was modified in place", function()
            training_output:sum():backward()
        end)
        assert(training_input.grad == nil and training.weight.grad == nil and training.bias.grad == nil,
            "failed CUDA BatchNorm training backwards wrote a gradient")

        local bf_values = {}
        for index = 1, 32 do bf_values[index] = ((index * 17 + 3) % 19 - 9) / 7 end
        local bf_logits = tensor(bf_values, { 2, 16 }):cast("bfloat16"):requires_grad_()
        local bf_labels = sm.indices({ 2, 5 }, { 2 }, { device = "cuda" })
        local bf_loss = sm.nn.cross_entropy(bf_logits, bf_labels)
        sm.no_grad(function() bf_logits:set_(9, 1, 1) end)
        check.fails("cross_entropy_rows saved input 1 was modified in place", function()
            bf_loss:backward()
        end)
        assert(bf_logits.grad == nil, "failed BF16 CUDA cross-entropy backward wrote a gradient")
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
