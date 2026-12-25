-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local model = sm.nn.Sequential({
    sm.nn.Linear(2, 3, { seed = 1 }),
    sm.nn.Linear(3, 1, { seed = 2 }),
})
assert(model:num_parameters() == 13 and model:num_parameters(true) == 13)
assert(sm.nn.count_parameters(model) == 13 and sm.nn.count_parameters(model, false) == 13)
assert(model:has_parameter("1.weight") == true and model:has_parameter("1.missing") == false)
model.layers[1]:register_buffer("scale", sm.ones({ 3 }))
assert(model:has_buffer("1.scale") == true and model:has_buffer("scale") == false)
assert(model:num_children() == 2)
assert(model:num_modules() == 3 and model:has_submodule("1") == true and model:has_submodule("missing") == false)
assert(model:num_buffers() == 1 and #model:buffers() == 1)
model.layers[1].weight:requires_grad_(false)
assert(model:num_parameters() == 13 and model:num_parameters(true) == 7)
assert(#model:trainable_parameters() == 3)
assert(sm.nn.count_parameters(model, true) == 7)
assert(model:num_trainable_parameters() == 7)
local trainable_names = {}
for name in model:named_trainable_parameters() do trainable_names[#trainable_names + 1] = name end
assert(#trainable_names == 3 and trainable_names[1] ~= "1.weight")
assert(model:num_trainable_parameters() == 7)
local trainable_names = {}
for name in model:named_trainable_parameters() do trainable_names[#trainable_names + 1] = name end
assert(#trainable_names == 3 and trainable_names[1] ~= "1.weight")
model:requires_grad_(false)
assert(model:num_parameters(true) == 0 and #model:trainable_parameters() == 0)
assert(model:num_parameters(false) == 13)
check.fails("expects a boolean flag", function() model:num_parameters("yes") end)
check.fails("expects a module", function() sm.nn.count_parameters({}) end)
assert(model:is_training() == false)
model:train()
assert(model:is_training() == true)
model:eval()
assert(model:is_training() == false)
model:train()
assert(model:is_training() == true)
model:unfreeze():requires_grad_(false)
assert(model:freeze() == model and model:num_parameters(true) == 0)
assert(model:unfreeze() == model and model:num_parameters(true) == 13)
print("PASS Module num_parameters/trainable_parameters/freeze/is_training/has_parameter/has_buffer and count_parameters")
