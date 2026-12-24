-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local device = arg[1] or "cpu"
local function tensor(values, shape, options)
    local merged = {}
    if options then for key, value in pairs(options) do merged[key] = value end end
    merged.device = device
    return sm.tensor(values, shape, merged)
end

local mask = tensor({ 0, -1 }, { 2, 1 })
local values = tensor({ 3, 4, 5 })
check.tensor(sm.where(mask, values, 9), { 2, 3 }, { 9, 9, 9, 3, 4, 5 })
check.gradient(function(left, right) return sm.where(mask, left, right) end, { values, tensor({ 9 }, {}) })
local mask_only = sm.grad(function(x) return sm.where(x, 1, 2):sum() end)(mask)
check.tensor(mask_only, { 2, 1 }, { 0, 0 })

local frames = tensor({ 1, 2, 3, 4, 0 / 0, 0 / 0 }, { 3, 2 }):slice(1, 2, 3)
check.tensor(sm.where(tensor({ 1, 0 }, { 2, 1 }), frames, 7), { 2, 2 }, { 3, 4, 7, 7 })
check.tensor(sm.where(tensor({ 0, -1 }, { 2, 1 }), 7, frames), { 2, 2 }, { 3, 4, 7, 7 })

local elements = tensor({ 1, 0 / 0, 0 / 0, 4 }, { 2, 2 }):requires_grad_()
local selected = sm.where(tensor({ 0, -1, 1, 0 }, { 2, 2 }), -0.0, elements)
check.tensor(selected, { 2, 2 }, { 1, 0, 0, 4 })
assert(1 / selected:get(1, 2) == -math.huge)
selected:sum():backward()
check.tensor(elements.grad, { 2, 2 }, { 1, 0, 0, 1 })

local mask_fixture = require("tests.fixtures.where_masks")
for _, case in ipairs(mask_fixture.cases) do
    local mask = tensor(case.mask, case.mask_shape, { dtype = case.mask_dtype })
    local yes = tensor(case.yes, case.yes_shape, { dtype = "float64" })
    local no = tensor(case.no, case.no_shape, { dtype = "float64" })
    local selected_mask = sm.where(mask, yes, no)
    check.tensor(selected_mask, case.expected_shape, case.expected, 1e-12)
    local method_result = mask:where(yes, no)
    check.tensor(method_result, case.expected_shape, case.expected, 1e-12)
end
local int32_mask = tensor({ 0, 1, -1, 0 }, { 4 }, { dtype = "int32" })
local int32_values = tensor({ 1, 2, 3, 4 }, { 4 }):requires_grad_()
check.tensor(sm.where(int32_mask, int32_values, 9), { 4 }, { 9, 2, 3, 9 })
sm.where(int32_mask, int32_values, 9):sum():backward()
check.tensor(int32_values.grad, { 4 }, { 0, 1, 1, 0 })
local jit_where = sm.jit(function(mask, x) return sm.where(mask, x, 0) end)
check.tensor(jit_where(int32_mask, int32_values), { 4 }, { 0, 2, 3, 0 })
local int64_mask = tensor({ 0, 2 }, { 2, 1 }, { dtype = "int64" })
local frames = tensor({ 1, 2, 3, 4 }, { 2, 2 })
check.tensor(sm.where(int64_mask, frames, -1), { 2, 2 }, { -1, -1, 3, 4 })
local leading_mask = tensor({ 1, 0, 0, 1, 1, 0 }, { 1, 1, 2, 3 })
local wide_frames = tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }, { 1, 2, 2, 3 })
check.tensor(sm.where(leading_mask, wide_frames, -7), { 1, 2, 2, 3 }, {
    1, -7, -7, 4, 5, -7, 7, -7, -7, 10, 11, -7,
})

if arg and arg[1] then print("PASS " .. device .. " where boolean/integer/float masks, gradients, and JIT") end
