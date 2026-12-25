-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function exact(input) return sm.nn.gelu(input, "none") end
local function reference(input) return input * (0.5 + 0.5 * (input / math.sqrt(2)):erf()) end

return function(device)
    local input = sm.tensor({ -1, 0, 1 }, nil, { device = device })
    check.tensor(sm.nn.gelu(input):to("cpu"), { 3 }, { -0.158808, 0, 0.841192 }, 1e-6)
    check.gradient(sm.nn.gelu, { input })
    check.tensor(exact(input):to("cpu"), { 3 }, { -0.15865525, 0, 0.84134475 }, 1e-6)
    check.gradient(exact, { input })

    local values = { 0, 0, 0, -12, -3.5, -0.25, 0, 1.2, 20 }
    local a = sm.tensor(values, { 3, 3 }, { device = device }):slice(1, 2, 3)
    local b = a:to(device)
    a:requires_grad_()
    b:requires_grad_()
    local seed = sm.tensor({ 0.4, 0.7, 1.2, -1.5, -0.3, 0.2 }, { 2, 3 }, { device = device })
    local actual, allocations = check.allocations(exact, a)
    do
        local values_bf = { 0.2, -0.4, 0.7, 1.1, -1.3, 0.5, 2.0, -0.8 }
        local probe = sm.tensor({ 0.3, -0.5, 0.8, 0.2, -0.1, 0.6, 0.4, -0.7 }, { 2, 4 }, { device = device })
        for _, approximation in ipairs({ "tanh", "none" }) do
            local bf_raw = sm.tensor(values_bf, { 2, 4 }, { device = device }):cast("bfloat16")
            local bf_input = bf_raw:requires_grad_()
            local ref_input = bf_raw:detach():cast("float32"):requires_grad_()
            local output = sm.nn.gelu(bf_input, approximation)
            assert(output:dtype() == "bfloat16")
            local ref_output = sm.nn.gelu(ref_input, approximation):cast("bfloat16")
            assert((output:cast("float32") - ref_output:cast("float32")):abs():max():get() == 0)
            local loss = (output:cast("float32") * probe):sum()
            loss:backward()
            local ref_loss = (ref_output:cast("float32") * probe):sum()
            ref_loss:backward()
            assert(bf_input.grad and bf_input.grad:dtype() == "float32" and bf_input.grad:isfinite():all():get())
            assert((bf_input.grad - ref_input.grad):abs():max():get() <= 1e-5)
        end
    end
    if device == "cuda" then assert(allocations == 1, "GELU forward should allocate only its result") end
    local expected = reference(b)
    assert((actual - expected):abs():max():get() <= 2e-6, "exact GELU forward differs from the composition")
    actual:backward(seed)
    expected:backward(seed)
    assert((a.grad - b.grad):abs():max():get() <= 2e-6, "exact GELU backward differs from the composition")

    a:zero_grad()
    b:zero_grad()
    local strided_seed = seed:reshape({ 3, 2 }):transpose(1, 2)
    exact(a):backward(strided_seed)
    reference(b):backward(strided_seed)
    assert((a.grad - b.grad):abs():max():get() <= 2e-6, "exact GELU strided gradient differs from the composition")
    assert((exact(a:transpose(1, 2)) - reference(b:transpose(1, 2))):abs():max():get() <= 2e-6)
    assert(exact(sm.tensor({}, { 2, 0 }, { device = device })):numel() == 0)
    local compiled = sm.jit(exact)
    assert((compiled(a) - reference(b)):abs():max():get() <= 2e-6)
    do
        local point = sm.tensor({ 0.2, -0.4, 0.7, 0.1, -0.3, 0.5, 0.2, -0.1 }, { 2, 4 }, { device = device })
        local direction = sm.tensor({ 0.1, 0.2, -0.1, 0.3, 0.2, -0.1, 0.3, 0.1 }, { 2, 4 }, { device = device })
        local function objective(value)
            local output = sm.nn.gelu(value)
            return (output * output * output):sum()
        end
        local first = sm.grad(objective)
        local reverse = sm.grad(function(value)
            return (first(value) * direction):sum()
        end)(point)
        local _, mixed = sm.jvp(first, { point }, { direction })
        assert((reverse - mixed):abs():max():get() <= 1e-4,
            "GELU tanh jvp(grad) differs from grad(grad)")
    end
    if device == "cuda" then
        local values, seed_values = {}, {}
        for index = 1, 24 do
            values[index] = ((index * 13 + 5) % 29 - 14) / 9
            seed_values[index] = ((index * 11 + 1) % 23 - 11) / 13
        end
        local function run(target)
            local value = sm.tensor(values, { 2, 3, 4 }, { device = target })
            local seed = sm.tensor(seed_values, { 2, 3, 4 }, { device = target })
            local output = sm.nn.gelu(value)
            local gradient = sm.grad(function(a) return (sm.nn.gelu(a) * seed):sum() end)(value)
            return output:to("cpu"), gradient:to("cpu")
        end
        local cpu_values, cuda_values = { run("cpu") }, { run("cuda") }
        for index = 1, 2 do
            assert((cpu_values[index] - cuda_values[index]):abs():max():get() <= 3e-6,
                "GELU tanh CPU/CUDA mismatch in output or gradient " .. index)
        end
        sm.no_grad(function()
            local fused, allocations = check.allocations(sm.nn.gelu, a)
            assert(allocations == 1, "CUDA tanh GELU forward should allocate only its result")
            local inner = math.sqrt(2 / math.pi) * b * (1 + 0.044715 * b * b)
            local expected_tanh = 0.5 * b * (1 + inner:tanh())
            assert((fused - expected_tanh):abs():max():get() <= 3e-6,
                "fused CUDA tanh GELU differs from composition")
        end)
        local tanh_saved_input = sm.tensor(values, { 2, 3, 4 }, { device = "cuda" }):requires_grad_()
        local tanh_saved = sm.nn.gelu(tanh_saved_input)
        sm.no_grad(function() tanh_saved_input:set_(0.5, 1, 1, 1) end)
        check.fails("gelu_tanh saved input 1 was modified in place", function()
            tanh_saved:sum():backward()
        end)
        local saved = exact(a)
        sm.no_grad(function() a:set_(0.5, 1, 1) end)
        check.fails("modified in place", function() saved:backward(seed) end)
        sm.autocast({ activations = "bfloat16" }, function()
            local source = sm.tensor({ 0.2, -0.4, 0.7, 1.1, -1.3, 0.5, 2.0, -0.8 }, { 2, 4 }, { device = "cuda" })
            local bf = source:cast("bfloat16"):requires_grad_()
            local fused = sm.nn.gelu(bf)
            assert(fused:dtype() == "bfloat16", "BF16 autocast tanh GELU should return BF16")
            local reference = sm.tensor({ 0.2, -0.4, 0.7, 1.1, -1.3, 0.5, 2.0, -0.8 }, { 2, 4 }, { device = "cuda" })
            local expected = sm.nn.gelu(reference):cast("bfloat16")
            assert((fused:cast("float32") - expected:cast("float32")):abs():max():get() <= 0.02)
            fused:cast("float32"):sum():backward()
            assert(bf.grad and bf.grad:dtype() == "float32" and bf.grad:isfinite():all():get())
        end)
    end
    print("PASS " .. device .. " exact GELU output, gradients, offsets, views, and JIT fallback")
end
