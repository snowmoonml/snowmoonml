-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local mask = sm.tensor({ 0, -1 }, { 2, 1 })
local values = sm.tensor({ 3, 4, 5 })
check.tensor(sm.where(mask, values, 9), { 2, 3 }, { 9, 9, 9, 3, 4, 5 })
check.gradient(function(left, right) return sm.where(mask, left, right) end, { values, sm.tensor({ 9 }, {}) })
local mask_only = sm.grad(function(x) return sm.where(x, 1, 2):sum() end)(mask)
check.tensor(mask_only, { 2, 1 }, { 0, 0 })

local frames = sm.tensor({ 1, 2, 3, 4, 0 / 0, 0 / 0 }, { 3, 2 }):slice(1, 2, 3)
check.tensor(sm.where(sm.tensor({ 1, 0 }, { 2, 1 }), frames, 7), { 2, 2 }, { 3, 4, 7, 7 })
check.tensor(sm.where(sm.tensor({ 0, -1 }, { 2, 1 }), 7, frames), { 2, 2 }, { 3, 4, 7, 7 })

local elements = sm.tensor({ 1, 0 / 0, 0 / 0, 4 }, { 2, 2 }):requires_grad_()
local selected = sm.where(sm.tensor({ 0, -1, 1, 0 }, { 2, 2 }), -0.0, elements)
check.tensor(selected, { 2, 2 }, { 1, 0, 0, 4 })
assert(1 / selected:get(1, 2) == -math.huge)
selected:sum():backward()
check.tensor(elements.grad, { 2, 2 }, { 1, 0, 0, 1 })
