-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local values = sm.tensor({ -1.5, -0.5, 0, 0.5, 1.5 }, { 5 })
local inputs = {
    relu = values, leaky_relu = values, elu = values, selu = values,
    gelu = values, silu = values, swish = values, mish = values,
    hardswish = values, softsign = values,
}
for _, name in ipairs({ "relu", "leaky_relu", "elu", "selu", "gelu", "silu", "swish", "mish", "hardswish", "softsign" }) do
    local top = sm[name](inputs[name])
    local method = inputs[name][name](inputs[name])
    check.tensor(method, { 5 }, top:to_table(), 1e-6)
    assert(sm.nn[name] ~= nil, "missing nn." .. name)
    local nn_result = sm.nn[name](inputs[name])
    check.tensor(nn_result, { 5 }, top:to_table(), 1e-6)
end
check.tensor(sm.relu(values), { 5 }, { 0, 0, 0, 0.5, 1.5 }, 0)
check.tensor(sm.softsign(values), { 5 }, { -0.6, -1 / 3, 0, 1 / 3, 0.6 }, 1e-6)
local bf = sm.cast(values, "bfloat16")
for _, name in ipairs({ "relu", "leaky_relu", "elu", "selu", "gelu", "silu", "mish", "hardswish", "softsign" }) do
    local result = sm[name](bf)
    assert(result:dtype() == "bfloat16", name .. " should preserve BF16")
end
local grad = sm.grad(function(x) return (sm.relu(x) + sm.gelu(x) + sm.silu(x) + sm.mish(x)):sum() end)(values)
assert(grad:shape()[1] == 5)
check.fails("relu expects a tensor", function() sm.relu(nil) end)
print("PASS top-level activation exports, Tensor methods, BF16, gradients, validation")
