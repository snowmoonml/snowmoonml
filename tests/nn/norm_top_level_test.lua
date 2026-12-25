-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local input = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
local options = { normalized_shape = 3 }
local layer = sm.layer_norm(input, options)
check.tensor(input:layer_norm(options), { 2, 3 }, layer:to_table({ flat = true }), 0)
check.tensor(sm.nn.layer_norm(input, options), { 2, 3 }, layer:to_table({ flat = true }), 0)

local grouped = { groups = 1, axis = 2 }
local group = sm.group_norm(input, grouped)
check.tensor(input:group_norm(grouped), { 2, 3 }, group:to_table({ flat = true }), 0)
check.tensor(sm.nn.group_norm(input, grouped), { 2, 3 }, group:to_table({ flat = true }), 0)

local instance_input = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 1, 2, 3 })
local instance = sm.instance_norm(instance_input)
check.tensor(instance_input:instance_norm(), { 1, 2, 3 }, instance:to_table({ flat = true }), 0)
check.tensor(sm.nn.instance_norm(instance_input), { 1, 2, 3 }, instance:to_table({ flat = true }), 0)

local rms = sm.rms_norm(input, { normalized_shape = 3 })
check.tensor(input:rms_norm({ normalized_shape = 3 }), { 2, 3 }, rms:to_table({ flat = true }), 0)
check.tensor(sm.nn.rms_norm(input, { normalized_shape = 3 }), { 2, 3 }, rms:to_table({ flat = true }), 0)

local lrn_options = { size = 2 }
local lrn = sm.local_response_norm(input, lrn_options)
check.tensor(input:local_response_norm(lrn_options), { 2, 3 }, lrn:to_table({ flat = true }), 0)
check.tensor(sm.nn.local_response_norm(input, lrn_options), { 2, 3 }, lrn:to_table({ flat = true }), 0)

local bf = sm.cast(input, "bfloat16")
assert(sm.layer_norm(bf, options):dtype() == "bfloat16")
assert(sm.rms_norm(bf, { normalized_shape = 3 }):dtype() == "bfloat16")
check.fails("layer_norm expects an input tensor", function() sm.layer_norm(nil, options) end)
print("PASS top-level layer_norm/group_norm/instance_norm/rms_norm/local_response_norm and Tensor methods")
