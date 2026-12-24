-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local x = sm.tensor({ -8, -2, -5, -4 }, { 2, 2 })
check.tensor(sm.max(x), {}, { -2 })
check.tensor(x:max(2, true), { 2, 1 }, { -2, -4 })
check.tensor(x:transpose(1, 2):max(2), { 2 }, { -5, -2 })
check.tensor(sm.tensor({}, { 2, 0 }):max(1), { 0 }, {})
check.fails("non-empty reduction", function() sm.max(sm.tensor({})) end)
local nan = sm.tensor({ 1, 0/0, 2 }):max():get()
assert(nan ~= nan)
check.gradient(function(a) return a:max(2) end, { x })
check.gradient(sm.max, { x })
local tied = sm.tensor({ 2, 2, 1 }):requires_grad_()
tied:max():backward()
check.tensor(tied.grad, { 3 }, { 0.5, 0.5, 0 })

do
    local values = { 5, -2, 7, 1, 4, 9, 3, 8, 6, 0, -4, 11 }
    local base = sm.tensor(values, { 2, 2, 3 })
    local transposed = base:transpose(1, 3) -- { 3, 2, 2 }
    local contiguous = transposed:contiguous()
    check.tensor(transposed:max(3), { 3, 2 }, contiguous:max(3):to_table({ flat = true }))
    check.tensor(transposed:max(3, true), { 3, 2, 1 }, contiguous:max(3, true):to_table({ flat = true }))
    check.tensor(base:transpose(1, 2):max({ 1, 3 }), { 2 }, { 9, 11 })
    check.tensor(sm.min(transposed), {}, { -4 })
    local double = base:cast("float64")
    assert(double:max():dtype() == "float64")
    check.tensor(double:max(), {}, { 11 })
    local ints = sm.indices({ 4, -1, 8, 2, 5, 3 }, { 2, 3 })
    check.tensor(ints:transpose(1, 2):max(2), { 3 }, { 4, 5, 8 })
    check.tensor(ints:transpose(1, 2):min(1), { 2 }, { -1, 2 })
end
