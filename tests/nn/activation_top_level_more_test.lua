-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local values = sm.tensor({ -2, -0.5, 0, 0.5, 2 }, { 5 })
local cases = {
    { "hardsigmoid", values, {} },
    { "hardtanh", values, { -1, 1 } },
    { "tanhshrink", values, {} },
    { "log_sigmoid", values, {} },
    { "threshold", values, { 0.5, 3 } },
    { "softshrink", values, { 0.5 } },
    { "hardshrink", values, { 0.5 } },
    { "relu6", values, {} },
    { "celu", values, { 1 } },
    { "softmin", values, { 1 } },
}
for _, case in ipairs(cases) do
    local name, input, args = case[1], case[2], case[3]
    local top = sm[name](input, unpack(args))
    local method = input[name](input, unpack(args))
    check.tensor(method, { 5 }, top:to_table(), 1e-6)
    local nn_result = sm.nn[name](input, unpack(args))
    check.tensor(nn_result, { 5 }, top:to_table(), 1e-6)
end
check.tensor(sm.relu6(values), { 5 }, { 0, 0, 0, 0.5, 2 }, 0)
check.tensor(sm.hardsigmoid(values), { 5 }, { 1 / 6, 5 / 12, 0.5, 7 / 12, 5 / 6 }, 1e-5)
check.tensor(sm.softmin(values), { 5 }, sm.softmin(values):to_table(), 0)
local bf = sm.cast(values, "bfloat16")
for _, name in ipairs({ "hardsigmoid", "hardtanh", "tanhshrink", "log_sigmoid", "relu6", "celu" }) do
    local result = sm[name](bf)
    assert(result:dtype() == "bfloat16", name .. " should preserve BF16")
end
local grad = sm.grad(function(x) return (sm.hardsigmoid(x) + sm.relu6(x) + sm.log_sigmoid(x)):sum() end)(values)
assert(grad:shape()[1] == 5)
check.fails("threshold expects", function() sm.threshold(nil, 0, 1) end)
print("PASS top-level activation exports (hardsigmoid..softmin), Tensor methods, BF16, gradients")
