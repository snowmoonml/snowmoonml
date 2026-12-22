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
    if device == "cuda" then
        local saved = exact(a)
        sm.no_grad(function() a:set_(0.5, 1, 1) end)
        check.fails("modified in place", function() saved:backward(seed) end)
    end
    print("PASS " .. device .. " exact GELU output, gradients, offsets, views, and JIT fallback")
end
