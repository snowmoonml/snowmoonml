-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local memory = require("snowmoon.core.memory")
local tape = require("snowmoon.autograd.tape")

local function compare_with_cpu(width, offset)
    local values, seed = {}, {}
    for i = 1, 3 * width do values[i] = (offset or 0) + ((i * 17) % 29 - 14) / 8 end
    for i = 1, 2 * width do seed[i] = ((i * 11) % 19 - 9) / 4 end

    local function run(device)
        local layer = sm.nn.LayerNorm(width, 1e-3, device)
        sm.no_grad(function()
            layer.weight:mul_(1.5)
            layer.bias:add_(0.25)
        end)
        local input = sm.tensor(values, { 3, width }, { device = device }):slice(1, 2, 3):requires_grad_()
        local output = layer(input)
        output:backward(sm.tensor(seed, { width, 2 }, { device = device }):transpose(1, 2))
        return { output:to("cpu"), input.grad:to("cpu"), layer.weight.grad:to("cpu"), layer.bias.grad:to("cpu") }
    end

    local cpu, cuda = run("cpu"), run("cuda")
    for i, expected in ipairs(cpu) do
        assert((cuda[i] - expected):abs():max():get() <= 3e-6,
            ("LayerNorm width %d CPU/CUDA mismatch in output or gradient %d"):format(width, i))
    end
end

local function check_recomputed_rows()
    local width, rows = 384, 2
    local values, seeds = {}, {}
    for i = 1, (rows + 1) * width do values[i] = 2^18 + ((i * 17) % 29 - 14) / 8 end
    for i = 1, rows * width do seeds[i] = ((i * 11) % 19 - 9) / 4 end
    local gradient = sm.tensor(seeds, { width, rows }, { device = "cuda" }):transpose(1, 2)

    local function run(single_use)
        local layer = sm.nn.LayerNorm(width, 1e-3, "cuda", false)
        local source = sm.tensor(values, { rows + 1, width }, { device = "cuda" })
        local input = source:slice(1, 2, rows + 1):requires_grad_()
        local function evaluate()
            memory.collect()
            local before = sm.memory.stats().requested_bytes
            local result = layer(input)
            memory.collect()
            local retained = sm.memory.stats().requested_bytes - before
            result:backward(gradient)
            return { result, input.grad, layer.weight.grad }, retained
        end
        if single_use then return tape.single_use({ input, layer.weight }, evaluate) end
        return evaluate()
    end

    local expected, snapshot_bytes = run(false)
    local actual, row_bytes = run(true)
    assert(snapshot_bytes - row_bytes == rows * (width - 1) * 4, "LayerNorm must retain two floats per row")
    for i, value in ipairs(expected) do assert((value - actual[i]):abs():max():get() == 0) end

    local source = sm.tensor(values, { rows + 1, width }, { device = "cuda" })
    local input = source:slice(1, 2, rows + 1):requires_grad_()
    local layer = sm.nn.LayerNorm(width, 1e-3, "cuda", false)
    local retained = layer(input)
    tape.single_use({ input, layer.weight }, function()
        local result = layer(input)
        sm.no_grad(source.set_, source, 0, 2, 1)
        check.fails("saved input 1 was modified in place", function()
            result:backward(gradient)
        end)
    end)
    check.fails("saved input 1 was modified in place", function()
        retained:backward(gradient)
    end)
    local fresh_source = sm.tensor(values, { rows + 1, width }, { device = "cuda" })
    local fresh_input = fresh_source:slice(1, 2, rows + 1):requires_grad_()
    local fresh_layer = sm.nn.LayerNorm(width, 1e-3, "cuda", false)
    local fresh = fresh_layer(fresh_input)
    fresh:backward(gradient)
    assert((expected[2] - fresh_input.grad):abs():max():get() == 0)
end

return function(device)
    local norm = sm.nn.LayerNorm(2, 1e-5, device)
    local input = sm.tensor({ 1, 3, 2, 2 }, { 2, 2 }, { device = device })
    local expected = 1 / math.sqrt(1 + 1e-5)
    local output = norm(input)
    check.tensor(output:to("cpu"), { 2, 2 }, { -expected, expected, 0, 0 }, 1e-6)
    output:sum():backward()
    check.tensor(norm.weight.grad:to("cpu"), { 2 }, { -expected, expected }, 1e-6)
    check.tensor(norm.bias.grad:to("cpu"), { 2 }, { 2, 2 })
    check.gradient(function(x) return norm(x) end,
        { sm.tensor({ -1, 2, 0.5, 0.8 }, { 2, 2 }, { device = device }) })
    check.fails("width on the last axis", function() norm(sm.tensor({ 1 }, nil, { device = device })) end)

    local contiguous = sm.tensor({ 1, 3, 4, 0, 2, 4, -3, 1 }, { 2, 2, 2 }, { device = device })
    local strided = sm.tensor({ 1, 3, 2, 4, 4, 0, -3, 1 }, { 2, 2, 2 }, { device = device }):transpose(1, 2)
    local dense_output, strided_output = norm(contiguous):to("cpu"), norm(strided):to("cpu")
    assert((dense_output - strided_output):abs():max():get() <= 1e-6)
    check.gradient(function(x) return norm(x) end, { contiguous })
    local affine_norm = sm.nn.LayerNorm(3, 1e-3, device)
    sm.no_grad(function()
        affine_norm.weight:copy_(sm.tensor({ 0.7, 1.3, -0.4 }, { 3 }, { device = device }))
        affine_norm.bias:copy_(sm.tensor({ 0.2, -0.5, 0.9 }, { 3 }, { device = device }))
    end)
    local affine_input = sm.tensor({ 1, -2, 0.5, 3, 0.25, -1.5 }, { 2, 3 }, { device = device })
    local affine_output = affine_norm(affine_input)
    local affine_reference = require("snowmoon.ops.composites.layer_norm")(affine_input, 2, 3, 1e-3)
        * affine_norm.weight + affine_norm.bias
    assert((affine_output - affine_reference):abs():max():get() <= 1e-6,
        "fused LayerNorm affine output differs from composition")
    check.gradient(function(x) return affine_norm(x) end, { affine_input })
    local weighted_norm = sm.nn.LayerNorm(3, 1e-3, device, false)
    sm.no_grad(function()
        weighted_norm.weight:copy_(sm.tensor({ 0.7, 1.3, -0.4 }, { 3 }, { device = device }))
    end)
    local weighted_output = weighted_norm(affine_input)
    local weighted_reference = require("snowmoon.ops.composites.layer_norm")(affine_input, 2, 3, 1e-3)
        * weighted_norm.weight
    assert((weighted_output - weighted_reference):abs():max():get() <= 1e-6,
        "fused LayerNorm weighted output differs from composition")
    local weighted_input = affine_input:detach():requires_grad_()
    local weighted_probe = sm.tensor({ 0.2, -0.5, 0.9, -0.1, 0.4, 0.3 }, { 2, 3 }, { device = device })
    local weighted_loss = (weighted_norm(weighted_input) * weighted_probe):sum()
    weighted_loss:backward()
    local composition_weight = weighted_norm.weight:detach():requires_grad_()
    local composition_input = affine_input:detach():requires_grad_()
    local composition_output = require("snowmoon.ops.composites.layer_norm")(composition_input, 2, 3, 1e-3)
        * composition_weight
    local composition_loss = (composition_output * weighted_probe):sum()
    composition_loss:backward()
    assert((weighted_input.grad - composition_input.grad):abs():max():get() <= 1e-6,
        "fused LayerNorm weighted input gradient differs from composition")
    assert((weighted_norm.weight.grad - composition_weight.grad):abs():max():get() <= 1e-6,
        "fused LayerNorm weighted weight gradient differs from composition")
    do
        local gain_values = { 0.7, 1.3, -0.4 }
        local bias_values = { 0.2, -0.5, 0.9 }
        local gain = sm.tensor(gain_values, { 3 }, { device = device })
        local bias = sm.tensor(bias_values, { 3 }, { device = device })
        local bf_layer = sm.nn.LayerNorm(3, 1e-3, device)
        local ref_layer = sm.nn.LayerNorm(3, 1e-3, device)
        bf_layer:load_state_dict({ weight = gain, bias = bias })
        ref_layer:load_state_dict({ weight = gain, bias = bias })
        local raw = sm.tensor({ 1, -2, 0.5, 3, 0.25, -1.5 }, { 2, 3 }, { device = device }):cast("bfloat16")
        local bf_input = raw:requires_grad_()
        local bf_output = bf_layer(bf_input)
        assert(bf_output:dtype() == "bfloat16")
        local ref_input = raw:detach():cast("float32"):requires_grad_()
        local ref_output = ref_layer(ref_input):cast("bfloat16")
        assert((bf_output:cast("float32") - ref_output:cast("float32")):abs():max():get() <= 1e-6,
            "BF16 LayerNorm output differs from FP32 cast reference")
        local bf_probe = sm.tensor({ 0.2, -0.5, 0.9, -0.1, 0.4, 0.3 }, { 2, 3 }, { device = device })
        local bf_loss = (bf_output:cast("float32") * bf_probe):sum()
        bf_loss:backward()
        local ref_loss = (ref_output:cast("float32") * bf_probe):sum()
        ref_loss:backward()
        assert(bf_input.grad:dtype() == "float32")
        assert((bf_input.grad - ref_input.grad):abs():max():get() <= 1e-5,
            "BF16 LayerNorm input gradient differs from FP32 reference")
        assert((bf_layer.weight.grad - ref_layer.weight.grad):abs():max():get() <= 1e-5,
            "BF16 LayerNorm weight gradient differs from FP32 reference")
        assert((bf_layer.bias.grad - ref_layer.bias.grad):abs():max():get() <= 1e-5,
            "BF16 LayerNorm bias gradient differs from FP32 reference")
        local bf_weighted = sm.nn.LayerNorm(3, 1e-3, device, false)
        local ref_weighted = sm.nn.LayerNorm(3, 1e-3, device, false)
        bf_weighted:load_state_dict({ weight = gain })
        ref_weighted:load_state_dict({ weight = gain })
        local bf_weighted_input = raw:detach():requires_grad_()
        local bf_weighted_output = bf_weighted(bf_weighted_input)
        assert(bf_weighted_output:dtype() == "bfloat16")
        local ref_weighted_input = raw:detach():cast("float32"):requires_grad_()
        local ref_weighted_output = ref_weighted(ref_weighted_input):cast("bfloat16")
        assert((bf_weighted_output:cast("float32") - ref_weighted_output:cast("float32")):abs():max():get() <= 1e-6)
        local weighted_loss = (bf_weighted_output:cast("float32") * bf_probe):sum()
        weighted_loss:backward()
        local ref_weighted_loss = (ref_weighted_output:cast("float32") * bf_probe):sum()
        ref_weighted_loss:backward()
        assert((bf_weighted_input.grad - ref_weighted_input.grad):abs():max():get() <= 1e-5)
        assert((bf_weighted.weight.grad - ref_weighted.weight.grad):abs():max():get() <= 1e-5)
    end
    local empty = sm.tensor({}, { 0, 2, 2 }, { device = device })
    check.tensor(norm(empty), { 0, 2, 2 }, {})

    do
        local transform_norm = sm.nn.LayerNorm(4, 1e-3, device)
        local point = sm.tensor({ 0.2, -0.4, 0.7, 0.1, -0.3, 0.5, 0.2, -0.1 }, { 2, 4 }, { device = device })
        local direction = sm.tensor({ 0.1, 0.2, -0.1, 0.3, 0.2, -0.1, 0.3, 0.1 }, { 2, 4 }, { device = device })
        local function objective(value)
            local output = transform_norm(value)
            return (output * output * output):sum()
        end
        local first = sm.grad(objective)
        local reverse = sm.grad(function(value)
            return (first(value) * direction):sum()
        end)(point)
        local _, mixed = sm.jvp(first, { point }, { direction })
        assert((reverse - mixed):abs():max():get() <= 1e-4,
            "LayerNorm jvp(grad) differs from grad(grad)")
    end

    do
        local bf_layer = sm.nn.LayerNorm(3, { epsilon = 1e-3, device = device, dtype = "bfloat16" })
        local ref_layer = sm.nn.LayerNorm(3, 1e-3, device)
        assert(bf_layer.weight:dtype() == "bfloat16" and bf_layer.bias:dtype() == "bfloat16")
        sm.no_grad(function()
            bf_layer.weight:copy_(sm.tensor({ 1.3, 0.7, -0.4 }, { 3 }, { device = device }):cast("bfloat16"))
            bf_layer.bias:copy_(sm.tensor({ 0.1, -0.2, 0.3 }, { 3 }, { device = device }):cast("bfloat16"))
            ref_layer.weight:copy_(bf_layer.weight:cast("float32"))
            ref_layer.bias:copy_(bf_layer.bias:cast("float32"))
        end)
        local raw = sm.tensor({ -1, 2, 0.5, 0.8, -0.4, 1.7 }, { 2, 3 }, { device = device })
        local input = raw:clone():requires_grad_()
        local output = bf_layer(input)
        local ref_input = raw:clone():requires_grad_()
        local ref_output = ref_layer(ref_input)
        assert((output - ref_output):abs():max():get() <= 1e-6)
        output:mul(sm.ones({ 2, 3 }, { device = device })):sum():backward()
        ref_output:mul(sm.ones({ 2, 3 }, { device = device })):sum():backward()
        assert(input.grad:dtype() == "float32")
        assert((input.grad - ref_input.grad):abs():max():get() <= 1e-5)
        assert(bf_layer.weight.grad and bf_layer.weight.grad:dtype() == "float32")
        assert(bf_layer.bias.grad and bf_layer.bias.grad:dtype() == "float32")
        check.fails("dtype must be float32, float64, or bfloat16", function()
            sm.nn.LayerNorm(3, { epsilon = 1e-3, device = device, dtype = "int32" })
        end)
    end
    do
        local plain = sm.nn.LayerNorm(2, { epsilon = 1e-5, device = device, affine = false })
        assert(#plain:parameters() == 0 and next(plain:state_dict()) == nil)
        local input = sm.tensor({ -1, 2, 0.5, 0.8 }, { 2, 2 }, { device = device })
        check.tensor(plain(input):to("cpu"), { 2, 2 }, norm(input):to("cpu"):to_table({ flat = true }))
        assert(plain(input):isfinite():all():get())
        local compiled_plain = sm.jit(plain)
        assert((compiled_plain(input) - plain(input)):abs():max():get() <= 1e-6)
        local tracked = input:clone():requires_grad_()
        plain(tracked):sum():backward()
        assert(tracked.grad and tracked.grad:isfinite():all():get())
        check.fails("affine=false cannot combine with weight", function()
            sm.nn.LayerNorm(2, { epsilon = 1e-5, device = device, affine = false,
                weight = sm.ones({ 2 }, { device = device }) })
        end)
        check.fails("affine must be a boolean", function()
            sm.nn.LayerNorm(2, { epsilon = 1e-5, device = device, affine = "no" })
        end)
    end
    local compiled = sm.jit(norm)    local compiled = sm.jit(norm)    local compiled = sm.jit(norm)
    local compiled_input = sm.tensor({ -1, 2, 0.5, 0.8 }, { 2, 2 }, { device = device })
    local eager_output = sm.no_grad(function() return norm(compiled_input) end)
    local compiled_output = sm.no_grad(function() return compiled(compiled_input) end)
    assert((compiled_output - eager_output):abs():max():get() <= 1e-6, "LayerNorm JIT output differs from eager")

    do
        local opts = { device = device, dtype = "float64" }
        local raw = sm.tensor({ 1, -2, 3, 4, 0.5, -1.5, 2.25, -0.75 }, { 2, 4 }, opts)
        local gain = sm.tensor({ 0.7, 1.3, -0.4, 1.1 }, { 4 }, opts)
        local offset = sm.tensor({ 0.2, -0.5, 0.9, -0.1 }, { 4 }, opts)
        local seed = sm.tensor({ 0.3, -0.2, 0.5, 0.7, -0.4, 0.6, -0.1, 0.25 }, { 2, 4 }, opts)
        local function reference(value, weight, bias)
            local mean = value:mean(2, true)
            local centered = value - mean
            local variance = (centered * centered):mean(2, true)
            local normalized = centered / (variance + 1e-5):sqrt()
            if weight then normalized = normalized * weight end
            if bias then normalized = normalized + bias end
            return normalized
        end
        local layer64 = sm.nn.LayerNorm(4, { device = device, dtype = "float64" })
        assert(layer64.weight:dtype() == "float64" and layer64.bias:dtype() == "float64")
        layer64:load_state_dict({ weight = gain, bias = offset })
        local output = layer64(raw)
        assert(output:dtype() == "float64")
        local expected = reference(raw, gain, offset)
        assert((output - expected):abs():max():get() <= 1e-12)
        local value = raw:clone():requires_grad_()
        local weight = gain:clone():requires_grad_()
        local bias = offset:clone():requires_grad_()
        local loss = (sm.nn.layer_norm(value, { normalized_shape = 4, weight = weight, bias = bias }) * seed):sum()
        loss:backward()
        local ref_value, ref_weight, ref_bias = raw:clone():requires_grad_(), gain:clone():requires_grad_(),
            offset:clone():requires_grad_()
        local ref_loss = (reference(ref_value, ref_weight, ref_bias) * seed):sum()
        ref_loss:backward()
        assert(value.grad:dtype() == "float64" and weight.grad:dtype() == "float64"
            and bias.grad:dtype() == "float64")
        assert((value.grad - ref_value.grad):abs():max():get() <= 1e-12)
        assert((weight.grad - ref_weight.grad):abs():max():get() <= 1e-12)
        assert((bias.grad - ref_bias.grad):abs():max():get() <= 1e-12)
        local compiled64 = sm.jit(function(x, w, b)
            return sm.nn.layer_norm(x, { normalized_shape = 4, weight = w, bias = b })
        end)
        assert((compiled64(raw, gain, offset) - expected):abs():max():get() <= 1e-12)
        local function objective(x)
            return (layer64(x) * layer64(x)):sum()
        end
        local direction = raw:clone()
        local first = sm.grad(objective)
        local reverse = sm.grad(function(x) return (first(x) * direction):sum() end)(raw)
        local _, mixed = sm.jvp(first, { raw }, { direction })
        assert(reverse:dtype() == "float64" and mixed:dtype() == "float64")
        assert((reverse - mixed):abs():max():get() <= 1e-10)
    end
    if device == "cuda" then
        for _, width in ipairs({ 1, 33, 128, 129, 383, 384, 512, 513 }) do compare_with_cpu(width) end
        compare_with_cpu(384, 2^18)
        local wide = sm.nn.LayerNorm(384, nil, device)
        local values = {}
        for i = 1, 384 do values[i] = i / 128 end
        local wide_input = sm.tensor(values, { 1, 1, 384 }, { device = device })
        local _, allocations = check.allocations(wide, wide_input)
        assert(allocations == 1, "fused CUDA LayerNorm forward should allocate one output tensor")
        sm.no_grad(function()
            local affine_input = sm.tensor({ 0.2, -0.4, 1.1, 0.3, -0.8, 0.6 }, { 2, 3 }, { device = device })
            local layer = sm.nn.LayerNorm(3, 1e-3, device)
            local reference = require("snowmoon.ops.composites.layer_norm")(affine_input, 2, 3, 1e-3) * layer.weight + layer.bias
            local fused, fused_allocations = check.allocations(function() return layer(affine_input) end)
            assert(fused_allocations == 1, "fused CUDA LayerNorm affine inference should allocate one output")
            assert((fused - reference):abs():max():get() <= 1e-6, "fused CUDA LayerNorm affine differs from composition")
        end)
        do
            local bf_layer = sm.nn.LayerNorm(256, 1e-3, "cuda")
            local values = {}
            for index = 1, 512 do values[index] = ((index * 17) % 29 - 14) / 8 end
            local bf_input = sm.tensor(values, { 2, 256 }, { device = "cuda" }):cast("bfloat16")
            sm.no_grad(function()
                local fused, allocations = check.allocations(function() return bf_layer(bf_input) end)
                assert(allocations == 1, "fused BF16 CUDA LayerNorm inference should allocate one output")
                local reference = bf_layer(bf_input:cast("float32")):cast("bfloat16")
                assert((fused:cast("float32") - reference:cast("float32")):abs():max():get() == 0,
                    "fused BF16 CUDA LayerNorm differs from FP32 kernel cast")
            end)
            local tracked_input = bf_input:requires_grad_()
            local output = bf_layer(tracked_input)
            assert(output:dtype() == "bfloat16")
            output:cast("float32"):sum():backward()
            assert(tracked_input.grad and tracked_input.grad:dtype() == "float32"
                and tracked_input.grad:isfinite():all():get())
            assert(bf_layer.weight.grad and bf_layer.weight.grad:dtype() == "float32"
                and bf_layer.weight.grad:isfinite():all():get())
        end
        check_recomputed_rows()
        print("PASS CUDA LayerNorm output and gradients, offset rows, and wide-row fallback")
        print("PASS CUDA LayerNorm row statistics, saved input versions, and retained snapshots")
    end
end
