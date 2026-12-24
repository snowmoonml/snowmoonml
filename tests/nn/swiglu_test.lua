-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    local function tensor(values, shape, tracked)
        return sm.tensor(values, shape, { device = device, requires_grad = tracked })
    end
    local gate_values = { -2, -0.5, 0, 0.5, 2, -1 }
    local up_values = { 1.5, -0.25, 2, 0.75, -1, 3 }
    local shape = { 2, 3 }
    local gate = tensor(gate_values, shape, true)
    local up = tensor(up_values, shape, true)
    local output = sm.nn.swiglu(gate, up)
    local expected = sm.nn.silu(tensor(gate_values, shape)) * tensor(up_values, shape)
    assert((output - expected):abs():max():get() <= 1e-6)
    output:sum():backward()
    local gate_reference = tensor(gate_values, shape, true)
    local up_reference = tensor(up_values, shape, true)
    local reference_output = sm.nn.silu(gate_reference) * up_reference
    reference_output:sum():backward()
    assert((gate.grad - gate_reference.grad):abs():max():get() <= 1e-6)
    assert((up.grad - up_reference.grad):abs():max():get() <= 1e-6)
    check.gradient(function(g, u) return sm.nn.swiglu(g, u) end, {
        tensor(gate_values, shape), tensor(up_values, shape),
    })
    assert(sm.nn.swiglu(tensor(gate_values, shape), tensor({ 1, 2, 3 }, { 3 })):shape()[2] == 3)
    check.fails("cannot broadcast", function() sm.jit(function(g, u) return sm.nn.swiglu(g, u) end)(
        tensor(gate_values, shape), tensor({ 1, 2 }, { 2 })) end)
    if device == "cuda" then
        local contiguous_gate = tensor(gate_values, shape)
        local contiguous_up = tensor(up_values, shape)
        sm.no_grad(function()
            local result, allocations = check.allocations(sm.nn.swiglu, contiguous_gate, contiguous_up)
            assert(allocations == 1, "CUDA swiglu forward should allocate only its result")
            assert((result - expected):abs():max():get() <= 1e-6)
        end)
        sm.autocast({ activations = "bfloat16" }, function()
            local bf_gate = tensor(gate_values, shape):cast("bfloat16"):requires_grad_()
            local bf_up = tensor(up_values, shape):cast("bfloat16"):requires_grad_()
            local bf_output = sm.nn.swiglu(bf_gate, bf_up)
            assert(bf_output:dtype() == "bfloat16")
            assert((bf_output:cast("float32") - expected:cast("bfloat16"):cast("float32")):abs():max():get() <= 0.03)
            bf_output:cast("float32"):sum():backward()
            assert(bf_gate.grad:dtype() == "float32" and bf_up.grad:dtype() == "float32")
            assert(bf_gate.grad:isfinite():all():get() and bf_up.grad:isfinite():all():get())
        end)
    end
    print("PASS " .. device .. " swiglu forward, gradients, broadcast fallback, and validation")
end
