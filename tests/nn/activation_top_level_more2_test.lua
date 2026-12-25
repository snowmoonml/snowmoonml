-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local logits = sm.tensor({ 1, 2, 3, 0, 0, 0 }, { 2, 3 })
check.tensor(sm.softmax(logits), { 2, 3 }, sm.softmax(logits):to_table({ flat = true }), 0)
check.tensor(logits:softmax(), { 2, 3 }, sm.softmax(logits):to_table({ flat = true }), 0)
check.tensor(logits:softmax(2), { 2, 3 }, sm.softmax(logits, 2):to_table({ flat = true }), 0)
local log_probs = sm.log_softmax(logits)
check.tensor(log_probs:exp(), { 2, 3 }, sm.softmax(logits):to_table({ flat = true }), 1e-6)
check.tensor(logits:log_softmax(), { 2, 3 }, log_probs:to_table({ flat = true }), 0)
check.tensor(sm.log_softmax(logits, 2), { 2, 3 }, log_probs:to_table({ flat = true }), 0)

local first = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 })
local second = sm.tensor({ 3, 4, 5, 6 }, { 2, 2 })
local glu = sm.glu(first, 2)
check.tensor(glu, { 2, 1 }, sm.glu(first, 2):to_table({ flat = true }), 0)
check.tensor(first:glu(2), { 2, 1 }, glu:to_table({ flat = true }), 0)
local swiglu = sm.swiglu(first, second)
assert(swiglu:shape()[1] == 2 and swiglu:shape()[2] == 2)
check.tensor(first:swiglu(second), { 2, 2 }, swiglu:to_table({ flat = true }), 0)
local weight = sm.tensor({ 2, 3 }, { 2 })
local prelu = sm.prelu(first, weight)
check.tensor(prelu, { 2, 2 }, sm.prelu(first, weight):to_table({ flat = true }), 0)
check.tensor(first:prelu(weight), { 2, 2 }, prelu:to_table({ flat = true }), 0)

local bf = sm.cast(logits, "bfloat16")
for _, name in ipairs({ "softmax", "log_softmax" }) do
    local result = sm[name](bf)
    assert(result:dtype() == "bfloat16", name .. " should preserve BF16")
end
assert(sm.glu(sm.cast(first, "bfloat16"), 2):dtype() == "bfloat16")
local prelu_bf = sm.prelu(sm.cast(first, "bfloat16"), sm.cast(weight, "bfloat16"))
assert(prelu_bf:dtype() == "bfloat16")
check.fails("softmax expects", function() sm.softmax(nil) end)
print("PASS top-level softmax/log_softmax/glu/swiglu/prelu, Tensor methods, BF16, validation")
