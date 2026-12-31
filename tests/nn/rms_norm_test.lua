-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local norm, RMSNorm = sm.nn.rms_norm, sm.nn.RMSNorm

return function(device)
    local function input(values, shape)
        return sm.tensor(values, shape, { device = device })
    end

    -- LibTorch 2.9.1 CPU reference with epsilon = 1e-5. The final two axes are a transposed view.
    local x = input({ 3, 4, 5, 1, 6, 2, -1, 2, -3, 4, -5, 6 }, { 2, 2, 3 }):transpose(2, 3)
    local w = input({ 0.5, 2, 1.3, -0.6, 0.9, 1.1 }, { 3, 2 })
    local upstream = (sm.arange(1, 13, { device = device, dtype = "float32" }) / 10):reshape({ 2, 3, 2 })
    local shape = { 2, 3, 2 }
    local expected = {
        0.3851643205, 0.5135524273, 1.335236311, -0.9243944287, 1.155492902, 0.56490767,
        -0.1283881068, 2.054209709, 0.6676181555, 0.7703287005, -0.6932957768, 1.69472301,
    }
    local expected_x_grad = {
        -0.02305340394, 0.09074641764, 0.05228643864, -0.133410722, 0.05572893843, 0.1455441713,
        0.1359784901, 0.2264146656, 0.2082145214, 0.0764683634, 0.3925288916, 0.0623036921,
    }
    local expected_w_grad = { -0.1027104855, 0.8730391264, 0.7703286409, -0.6676181555, -0.2054209709, 2.156920433 }
    local function joint(a, scale)
        return norm(a, { normalized_shape = { 3, 2 }, weight = scale })
    end
    local function loss(a, scale)
        return (joint(a, scale) * upstream):sum()
    end
    check.tensor(joint(x, w), shape, expected, 5e-7)
    local dx, dw = sm.grad(loss)(x, w)
    check.tensor(dx, shape, expected_x_grad, 5e-7)
    check.tensor(dw, { 3, 2 }, expected_w_grad, 5e-7)
    local contiguous = input({ 3, 1, 4, 6, 5, 2, -1, 4, 2, -5, -3, 6 }, { 2, 3, 2 })
    check.tensor(joint(contiguous, w), shape, expected, 5e-7)
    local contiguous_dx, contiguous_dw = sm.grad(loss)(contiguous, w)
    check.tensor(contiguous_dx, shape, expected_x_grad, 5e-7)
    check.tensor(contiguous_dw, { 3, 2 }, expected_w_grad, 5e-7)
    check.gradient(joint, { contiguous, w })
    check.gradient(joint, { x, w })
    local last_expected = {
        1.341639519, 0.4472131729, 0.7844644189, 1.176696658, 1.313063979, 0.5252255797,
        -0.3429969847, 1.371987939, 0.5252255797, -1.313063979, -0.6324554086, 1.264910817,
    }
    check.tensor(norm(x), shape, last_expected, 5e-7)
    check.tensor(norm(x, { normalized_shape = 2 }), shape, last_expected, 5e-7)
    do
        local transform_norm = RMSNorm(4, { device = device })
        local point = input({ 0.2, -0.4, 0.7, 0.1, -0.3, 0.5, 0.2, -0.1 }, { 2, 4 })
        local direction = input({ 0.1, 0.2, -0.1, 0.3, 0.2, -0.1, 0.3, 0.1 }, { 2, 4 })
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
            "RMSNorm jvp(grad) differs from grad(grad)")
    end

    local compiled = sm.jit(joint)
    check.tensor(compiled(x, w), shape, expected, 5e-7)

    local layer = RMSNorm({ 3, 2 }, { device = device })
    assert(#layer:parameters() == 1 and layer.weight:requires_grad())
    check.tensor(layer.weight, { 3, 2 }, { 1, 1, 1, 1, 1, 1 })
    layer:load_state_dict({ weight = w })
    local prediction = layer(x)
    check.tensor(prediction, shape, expected, 5e-7)
    local module_loss = (prediction * upstream):sum()
    module_loss:backward()
    check.tensor(layer.weight.grad, { 3, 2 }, expected_w_grad, 5e-7)
    local unweighted = RMSNorm(2, { affine = false, device = device })
    assert(#unweighted:parameters() == 0 and next(unweighted:state_dict()) == nil)
    check.tensor(unweighted(x), shape, last_expected, 5e-7)
    if device == "cuda" then
        local bf_unweighted = sm.tensor({ 1, 2, 3, 0.5, -2, 7, 0.5, -1 }, { 4, 2 },
            { device = "cuda" }):cast("bfloat16")
        local fused_unweighted = unweighted(bf_unweighted)
        assert(fused_unweighted:dtype() == "bfloat16")
        local reference_unweighted = sm.nn.rms_norm(bf_unweighted:cast("float32")):cast("bfloat16")
        check.tensor(fused_unweighted:to("cpu"), { 4, 2 }, reference_unweighted:to("cpu"):to_table({ flat = true }))
    end

    -- Same reference, including values that change if the normalized activation rounds before scaling.
    local bf = input({ 1, 2, 3, 0.5, -2, 7, 3, 4, 5 }, { 3, 3 }):cast("bfloat16")
    local gain = input({ 0.7, 0.9, 1.7 }):cast("bfloat16")
    local bf_expected = { 0.32421875, 0.83203125, 2.359375, 0.0830078125, -0.42578125, 2.828125,
        0.515625, 0.87890625, 2.078125 }
    local result = norm(bf, { weight = gain })
    assert(result:dtype() == "bfloat16")
    check.tensor(result, { 3, 3 }, bf_expected)
    check.tensor(norm(bf, { weight = gain:cast("float32") }), { 3, 3 }, bf_expected)
    local fp_gain = input({ 0.7, 0.9, 1.7 })
    local fp_expected = norm(bf:cast("float32"), { weight = fp_gain }):cast("bfloat16")
    check.tensor(norm(bf, { weight = fp_gain }), { 3, 3 }, fp_expected:to_table({ flat = true }))
    local bf_layer = RMSNorm(3, { device = device, dtype = "bfloat16" })
    assert(bf_layer.weight:dtype() == "bfloat16")
    bf_layer:load_state_dict({ weight = gain })
    check.tensor(bf_layer(bf), { 3, 3 }, bf_expected)
    local bf_grad_input = input({ 1, 2, 3, 0.5, -2, 7, 3, 4, 5 }, { 3, 3 }):cast("bfloat16"):requires_grad_()
    local bf_grad_weight = input({ 0.7, 0.9, 1.7 }):cast("bfloat16"):requires_grad_()
    norm(bf_grad_input, { weight = bf_grad_weight }):cast("float32"):sum():backward()
    assert(bf_grad_input.grad:dtype() == "float32" and bf_grad_weight.grad:dtype() == "float32")
    assert(bf_grad_input.grad:isfinite():all():get() and bf_grad_weight.grad:isfinite():all():get())

    local tiny = input({ 1e-4, 2e-4 })
    check.tensor(norm(tiny), { 2 }, { 0.03158332035, 0.0631666407 }, 1e-7)
    check.tensor(norm(tiny, { epsilon = 1e-3 }), { 2 }, { 0.003162238094, 0.006324476187 }, 1e-7)
    local zeros = sm.zeros({ 2, 3 }, { device = device }):requires_grad_()
    norm(zeros):sum():backward()
    check.tensor(zeros.grad, { 2, 3 }, { 316.22777, 316.22777, 316.22777, 316.22777, 316.22777, 316.22777 }, 3e-5)
    check.tensor(norm(sm.zeros({ 0, 3, 2 }, { device = device }), { normalized_shape = { 3, 2 } }), { 0, 3, 2 }, {})

    check.fails("trailing input dimensions", function() norm(x, { normalized_shape = { 2, 3 } }) end)
    check.fails("weight shape", function() norm(x, { weight = w }) end)
    check.fails("must be nonempty", function() norm(x, { normalized_shape = {} }) end)
    check.fails("must contain positive integer extents", function() RMSNorm({ 3, 0 }) end)
    check.fails("positive and finite in float32", function() norm(x, { epsilon = 1e-100 }) end)
    check.fails("positive and finite in float32", function() RMSNorm(2, { epsilon = math.huge }) end)
    check.fails("unknown RMSNorm option", function() RMSNorm(2, { bias = true }) end)
    check.fails("affine must be a boolean", function() RMSNorm(2, { affine = 1 }) end)
    check.fails("at least one axis", function() norm(input({ 1 }, {})) end)
    do
        local options64 = { device = device, dtype = "float64" }
        local raw = sm.tensor({ 1, 2, 3, 4, -2, 0.5, 1.5, -1 }, { 2, 2, 2 }, options64)
        local scale = sm.tensor({ 0.5, 1.5, -0.75, 2 }, { 2, 2 }, options64)
        local seed = sm.tensor({ 0.3, -0.4, 0.5, -0.2, 0.7, 0.1, -0.6, 0.25 }, { 2, 2, 2 }, options64)
        local function reference(value, weight)
            local mean = (value * value):reshape({ 2, 4 }):mean(2, true):reshape({ 2, 1, 1 })
            local normalized = value / (mean + 1e-5):sqrt()
            return weight ~= nil and normalized * weight or normalized
        end
        local expected = reference(raw, scale)
        local mixed_scale = sm.tensor({ 0.5, 1.5, -0.75, 2 }, { 2, 2 }, { device = device })
        assert(norm(raw, { normalized_shape = { 2, 2 }, weight = mixed_scale }):dtype() == "float64")
        local mixed_expected = norm(raw, { normalized_shape = { 2, 2 },
            weight = mixed_scale:cast("float64") })
        assert((norm(raw, { normalized_shape = { 2, 2 }, weight = mixed_scale }) - mixed_expected)
            :abs():max():get() <= 1e-12)
        local value = raw:clone():requires_grad_()
        local weight = scale:clone():requires_grad_()
        local output = norm(value, { normalized_shape = { 2, 2 }, weight = weight })
        assert(output:dtype() == "float64")
        assert((output - expected):abs():max():get() <= 1e-12)
        local loss = (output * seed):sum()
        loss:backward()
        local ref_value, ref_weight = raw:clone():requires_grad_(), scale:clone():requires_grad_()
        local reference_loss = (reference(ref_value, ref_weight) * seed):sum()
        reference_loss:backward()
        assert(value.grad:dtype() == "float64" and weight.grad:dtype() == "float64")
        assert((value.grad - ref_value.grad):abs():max():get() <= 1e-12)
        assert((weight.grad - ref_weight.grad):abs():max():get() <= 1e-12)
        local unweighted = norm(raw, { normalized_shape = { 2, 2 } })
        assert(unweighted:dtype() == "float64")
        assert((unweighted - reference(raw)):abs():max():get() <= 1e-12)
        local module64 = RMSNorm({ 2, 2 }, { device = device, dtype = "float64" })
        assert(module64.weight:dtype() == "float64")
        module64:load_state_dict({ weight = scale })
        assert((module64(raw) - expected):abs():max():get() <= 1e-12)
        local compiled = sm.jit(function(a, w)
            return norm(a, { normalized_shape = { 2, 2 }, weight = w })
        end)
        assert((compiled(raw, scale) - expected):abs():max():get() <= 1e-12)
        local function objective(a, w)
            local result = norm(a, { normalized_shape = { 2, 2 }, weight = w })
            return (result * result * result):sum()
        end
        local first = sm.grad(objective, { argnums = 1 })
        local direction_a = raw:clone()
        local direction_w = scale:clone()
        local _, mixed = sm.jvp(first, { raw, scale }, { direction_a, direction_w })
        assert(mixed:dtype() == "float64" and mixed:cast("float32"):isfinite():all():get())
    end
    if device == "cuda" then
        local rows = sm.rand({ 2, 2048 }, sm.random.key(81), { device = device })
        local scale = sm.rand({ 2048 }, sm.random.key(82), { device = device })
        local epsilon = 1e-6
        local expected = rows * (1 / ((rows * rows):mean(2, true) + epsilon):sqrt())
        local function check_wide()
            assert((norm(rows, { epsilon = epsilon }) - expected):abs():max():get() <= 3e-6)
            assert((norm(rows, { weight = scale, epsilon = epsilon }) - expected * scale):abs():max():get() <= 3e-6)
        end
        sm.no_grad(check_wide)

        local function compare_wide_bfloat16(row)
            local batch = sm.concat({ row, row, row, row, row }, 1)
            local fast = norm(row)
            local reference = norm(batch):slice(1, 1, 1)
            assert((fast:cast("float32") - reference:cast("float32")):abs():max():get() == 0)
        end
        compare_wide_bfloat16(sm.rand({ 1, 4096 }, sm.random.key(83), { device = device }):cast("bfloat16"))
        -- The squared sum lies on the float32 rounding boundary above one.
        local halfway = { 1, 2 ^ -12 }
        for i = 3, 2048 do halfway[i] = 0 end
        compare_wide_bfloat16(input(halfway, { 1, 2048 }):cast("bfloat16"))

        local values, scale_values, seed_values = {}, {}, {}
        for index = 1, 24 do
            values[index] = ((index * 13 + 5) % 29 - 14) / 9
            seed_values[index] = ((index * 11 + 1) % 23 - 11) / 13
        end
        for index = 1, 12 do
            scale_values[index] = ((index * 7 + 3) % 19 - 9) / 11
        end
        local function run(target)
            local value = sm.tensor(values, { 2, 3, 4 }, { device = target })
            local scale = sm.tensor(scale_values, { 3, 4 }, { device = target })
            local seed = sm.tensor(seed_values, { 2, 3, 4 }, { device = target })
            local output = norm(value, { normalized_shape = { 3, 4 }, weight = scale })
            local dx, dw = sm.grad(function(a, w)
                return (norm(a, { normalized_shape = { 3, 4 }, weight = w }) * seed):sum()
            end)(value, scale)
            return output:to("cpu"), dx:to("cpu"), dw:to("cpu")
        end
        local cpu_values, cuda_values = { run("cpu") }, { run("cuda") }
        for index = 1, 3 do
            assert((cpu_values[index] - cuda_values[index]):abs():max():get() <= 3e-6,
                "RMSNorm CPU/CUDA mismatch in output or gradient " .. index)
        end
    end
    print("PASS " .. device .. " RMSNorm LibTorch forward and gradients, float64, BF16 rounding, JIT, and module state")
end
