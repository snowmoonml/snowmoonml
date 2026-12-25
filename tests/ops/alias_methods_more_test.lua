-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local left = sm.tensor({ 1, 2, 3 }, { 3 })
local right = sm.tensor({ 3, 2, 1 }, { 3 })
check.tensor(left:equal(right):cast("float32"), { 3 }, { 0, 1, 0 }, 0)
check.tensor(left:not_equal(right):cast("float32"), { 3 }, { 1, 0, 1 }, 0)
check.tensor(left:greater(right):cast("float32"), { 3 }, { 0, 0, 1 }, 0)
check.tensor(left:greater_equal(right):cast("float32"), { 3 }, { 0, 1, 1 }, 0)
check.tensor(left:less(right):cast("float32"), { 3 }, { 1, 0, 0 }, 0)
check.tensor(left:less_equal(right):cast("float32"), { 3 }, { 1, 1, 0 }, 0)
check.tensor(sm.tensor({ 2, 4 }, { 2 }):rcp(), { 2 }, { 0.5, 0.25 }, 1e-6)
local row = sm.tensor({ 1, 2 }, { 1, 2 })
check.tensor(row:broadcast_to({ 2, 2 }), { 2, 2 }, { 1, 2, 1, 2 }, 0)
local other = sm.tensor({ 3, 4 }, { 1, 2 })
check.tensor(row:cat({ other }, 1), { 2, 2 }, { 1, 2, 3, 4 }, 0)
check.tensor(row:concatenate({ other }, 1), { 2, 2 }, { 1, 2, 3, 4 }, 0)
check.fails("Tensor:cat others must be a dense array", function() row:cat(nil, 1) end)
print("PASS comparison/rcp/broadcast_to/cat/concatenate Tensor methods")
