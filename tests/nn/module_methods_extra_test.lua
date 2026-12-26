-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local model = sm.nn.Sequential({
    sm.nn.Linear(2, 3, { seed = 1 }),
    sm.nn.Linear(3, 1, { seed = 2 }),
})
local children = {}
for child in model:children() do children[#children + 1] = child end
assert(#children == 2 and children[1] == model.layers[1] and children[2] == model.layers[2])
local names, list = {}, {}
for name, child in model:named_children() do
    names[#names + 1], list[#list + 1] = name, child
end
assert(#names == 2 and names[1] == "1" and names[2] == "2" and list[1] == model.layers[1])
local modules = {}
for module in model:modules() do modules[#modules + 1] = module end
assert(#modules == 3 and modules[1] == model and modules[2] == model.layers[1] and modules[3] == model.layers[2])
assert(model:get_parameter("1.weight") == model.layers[1].weight)
assert(model:get_parameter("missing") == nil)
model.layers[1]:register_buffer("scale", sm.ones({ 3 }))
assert(model:get_buffer("1.scale") == model.layers[1].scale)
assert(model:get_buffer("scale") == nil)
assert(model:get_submodule("1") == model.layers[1] and model:get_submodule("") == model)
assert(model:requires_grad_(false) == model)
for _, parameter in ipairs(model:parameters()) do assert(not parameter:requires_grad()) end
model:requires_grad_()
for _, parameter in ipairs(model:parameters()) do assert(parameter:requires_grad()) end
assert(model:requires_grad_(true) == model)
check.fails("nonempty string name", function() model:get_parameter("") end)
check.fails("nonempty string name", function() model:get_buffer("") end)
check.fails("expects a string name", function() model:get_submodule(1) end)
check.fails("has no submodule missing", function() model:get_submodule("missing") end)
check.fails("expects a boolean flag", function() model:requires_grad_(1) end)
model.layers[1]:register_parameter("alias", model.layers[1].weight)
assert(model:double() == model)
for _, parameter in ipairs(model:parameters()) do assert(parameter:dtype() == "float64" and parameter:requires_grad()) end
assert(model.layers[1].alias == model.layers[1].weight)
assert(model:bfloat16() == model)
assert(model.layers[1].weight:dtype() == "bfloat16" and model.layers[1].bias:dtype() == "bfloat16")
assert(model:half() == model and model.layers[2].weight:dtype() == "float16")
assert(model:float() == model and model.layers[2].weight:dtype() == "float32")
assert(model:to("cpu", "float64") == model)
assert(model.layers[1].weight:dtype() == "float64")
assert(model:to({ dtype = "float32" }) == model and model.layers[1].weight:dtype() == "float32")
assert(model:to({ device = "cpu", dtype = "float64" }) == model and model.layers[1].weight:dtype() == "float64")
model.layers[1]:register_buffer("tags", sm.indices({ 1, 2, 3 }, { 3 }))
assert(model:float() == model and model.layers[1].tags:dtype() == "int64")
check.fails("Module:to dtype must be a floating-point dtype", function() model:to({ dtype = "int32" }) end)
check.fails("unknown Module:to option", function() model:to({ dtype = "float32", bad = true }) end)
check.fails("requires a device or dtype", function() model:to({}) end)
check.fails("expected device", function() model:to("nonsense") end)
check.fails("expected device", function() model:to({ device = "nonsense" }) end)
print("PASS Module children/named_children/modules and parameter/buffer/submodule/device/dtype helpers")
