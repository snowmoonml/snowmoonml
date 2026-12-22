-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local dtype = require("snowmoon.core.dtype")
local silu = sm.nn.silu

local function reference(x)
    local exponential = math.exp(-math.abs(x))
    local denominator = 1 + exponential
    local sigmoid = (x < 0 and exponential or 1) / denominator
    return x * sigmoid, sigmoid + x * exponential / (denominator * denominator)
end

return function(device)
    local function input(values, shape)
        return sm.tensor(values, shape, { device = device })
    end
    local function flat(value)
        return value:to_table({ flat = true })
    end
    local function gradient(value)
        return sm.grad(function(x) return silu(x):cast("float32"):sum() end)(value)
    end

    -- LibTorch 2.9.1 CPU values for ordinary inputs in transposed view order.
    local x = input({ 1, -1, -80, -0.0, 0, 20 }, { 2, 3 }):transpose(1, 2)
    local expected = { 0.731058598, -0.0, -0.268941432, 0, -1.44388111e-33, 20 }
    local expected_grad = { 0.927670538, 0.5, 0.0723294839, 0.5, -1.42583259e-33, 1 }
    local result, allocations = check.allocations(silu, x)
    assert(allocations == 1, "FP32 SiLU should allocate one output")
    check.tensor(result, { 3, 2 }, expected, 2e-7)
    check.tensor(gradient(x), { 3, 2 }, expected_grad, 2e-7)
    assert(1 / result:get(1, 2) == -math.huge, "SiLU must preserve negative zero")
    check.gradient(silu, { x })
    check.tensor(silu(sm.zeros({ 0, 3 }, { device = device })), { 0, 3 }, {})

    -- A FP64 direct sigmoid reference retains values past expf(-x)'s overflow point.
    local tail = { -80, -90, -100, -104, -107, -108, -109 }
    local tail_x = input(tail)
    local tail_y, tail_grad = flat(silu(tail_x)), flat(gradient(tail_x))
    for i, value in ipairs(tail) do
        local y, dx = reference(value)
        assert(tail_y[i] == dtype.scalar(y) and tail_grad[i] == dtype.scalar(dx),
            "SiLU tail differs from FP64 reference at " .. value)
    end

    local wide = input({ -1e30, 1e30, math.huge, -math.huge, 0 / 0 })
    local wide_y, wide_grad = flat(silu(wide)), flat(gradient(wide))
    assert(1 / wide_y[1] == -math.huge and wide_y[2] == wide:get(2) and wide_y[3] == math.huge)
    assert(wide_grad[1] == 0 and wide_grad[2] == 1)
    assert(wide_y[4] ~= wide_y[4] and wide_y[5] ~= wide_y[5])
    for i = 3, 5 do assert(wide_grad[i] ~= wide_grad[i]) end

    local bf16 = dtype.resolve("bfloat16")
    local inputs, reference_values, reference_gradients = {}, {}, {}
    for bits = 0, 65535 do
        if bits % 32768 < 0x7f80 then
            local value = bf16.decode(bits)
            local y, dx = reference(value)
            inputs[#inputs + 1] = value
            reference_values[#reference_values + 1] = bf16.decode(bf16.encode(y))
            reference_gradients[#reference_gradients + 1] = dtype.scalar(dx)
        end
    end
    local low_precision = input(inputs):cast("bfloat16")
    local rounded, grad = silu(low_precision), gradient(low_precision)
    assert(rounded:dtype() == "bfloat16" and grad:dtype() == "float32")
    local rounded_values, gradients = flat(rounded), flat(grad)
    assert(#rounded_values == 65280 and #gradients == #rounded_values)
    for i, value in ipairs(rounded_values) do
        assert(value == reference_values[i], "SiLU BF16 rounding differs at " .. inputs[i])
        assert(math.abs(gradients[i] - reference_gradients[i]) <= 2e-7,
            "SiLU BF16 input gradient differs at " .. inputs[i])
    end
    local gate = input({ -7.75 }):cast("bfloat16")
    local staged = (silu(gate):cast("float32") * 0.171875):cast("bfloat16")
    check.tensor(staged, { 1 }, { -0.000576019287109375 })

    local function gated(a, b) return silu(a) * b end
    local up = sm.full({ 3, 2 }, 2, { device = device })
    local fused = sm.jit(gated)
    local compiled, fused_allocations = check.allocations(fused, x, up)
    assert(fused_allocations == 1, "FP32 SiLU should fuse with the gate multiplication in inference")
    check.tensor(compiled, { 3, 2 }, flat(gated(x, up)))
    local dx, db = sm.grad(function(a, b) return fused(a, b):sum() end)(x, up)
    check.tensor(dx, { 3, 2 }, flat(gradient(x) * 2))
    check.tensor(db, { 3, 2 }, flat(silu(x)))

    local tracked = input({ 2 }):requires_grad_()
    local saved = silu(tracked)
    sm.no_grad(function() tracked:set_(3, 1) end)
    check.fails("silu saved input 1 was modified in place", function() saved:backward() end)
    check.fails("SiLU expects a floating-point tensor", function()
        silu(sm.indices({ 1 }, nil, { device = device }))
    end)
    print("PASS " .. device .. " SiLU LibTorch values and gradients, FP64 tail, all finite BF16 inputs, and JIT")
end
