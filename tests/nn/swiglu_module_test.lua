-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local gate = sm.tensor({ 1, -2, 3, 0.5 }, { 2, 2 })
local up = sm.tensor({ 2, 4, -1, 0.25 }, { 2, 2 })
local module = sm.nn.SwiGLU()
local actual = module(gate, up)
local expected = sm.nn.swiglu(gate, up)
check.tensor(actual, { 2, 2 }, expected:to_table()[1] ~= nil and {
    expected:get(1, 1), expected:get(1, 2), expected:get(2, 1), expected:get(2, 2),
} or {}, 1e-6)
local grad_gate, grad_up = sm.grad(function(a, b) return sm.nn.SwiGLU()(a, b):sum() end)(gate, up)
assert(grad_gate:isfinite():all():get() and grad_up:isfinite():all():get())
local bf = module(gate:cast("bfloat16"), up:cast("bfloat16"))
assert(bf:dtype() == "bfloat16" and bf:isfinite():all():get())
check.fails("broadcast", function()
    module(gate, sm.ones({ 3 }))
end)
print("PASS SwiGLU module matches functional helper and propagates gradients")
