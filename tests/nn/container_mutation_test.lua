-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local sequential = sm.nn.Sequential(sm.nn.Linear(2, 2, { seed = 1 }))
local second = sm.nn.Linear(2, 1, { seed = 2 })
assert(sequential:append(second) == sequential)
assert(#sequential.layers == 2 and sequential.layers[2] == second and sequential:get_submodule("2") == second)
local third = sm.nn.Linear(1, 1, { seed = 3 })
assert(sequential:extend({ third }) == sequential)
assert(#sequential.layers == 3 and #sequential:parameters() == 6)
assert(sequential(sm.ones({ 1, 2 })):shape()[2] == 1)
check.fails("expects a module", function() sequential:append(1) end)
check.fails("module arguments", function() sequential:extend({ 1 }) end)

local module_list = sm.nn.ModuleList({ sm.nn.Linear(2, 2, { seed = 4 }) })
local added = sm.nn.Linear(2, 2, { seed = 5 })
assert(module_list:append(added) == module_list)
assert(module_list[2] == added and #module_list:parameters() == 4)
assert(module_list:extend({ sm.nn.Linear(2, 2, { seed = 6 }) }) == module_list)
assert(module_list[3] ~= nil and #module_list:parameters() == 6)
check.fails("expects a module", function() module_list:append({}) end)

local a = sm.tensor({ 1 }, { 1 }):requires_grad_()
local b = sm.tensor({ 2 }, { 1 }):requires_grad_()
local parameter_list = sm.nn.ParameterList({ a })
assert(parameter_list:append(b) == parameter_list)
assert(parameter_list[2] == b and parameter_list:get_parameter("2") == b and #parameter_list:parameters() == 2)
local c = sm.tensor({ 3 }, { 1 }):requires_grad_()
assert(parameter_list:extend({ c }) == parameter_list)
assert(parameter_list[3] == c and #parameter_list:parameters() == 3)
check.fails("expects a tensor", function() parameter_list:append(1) end)

local d = sm.tensor({ 4 }, { 1 })
local dictionary = sm.nn.ParameterDict({ zeta = sm.tensor({ 1 }, { 1 }), alpha = d })
local keys = {}
for name in dictionary:keys() do keys[#keys + 1] = name end
assert(#keys == 2 and keys[1] == "alpha" and keys[2] == "zeta")
local values = {}
for value in dictionary:values() do values[#values + 1] = value end
assert(values[1] == d)
local items = {}
for name, value in dictionary:items() do items[#items + 1] = { name = name, value = value } end
assert(items[1].name == "alpha" and items[1].value == d and items[2].name == "zeta")
assert(dictionary:get("alpha") == d and dictionary:get("missing") == nil)
local replacement = sm.tensor({ 9 }, { 1 })
local extra = sm.tensor({ 10 }, { 1 })
assert(dictionary:update({ alpha = replacement, beta = extra }) == dictionary)
assert(dictionary:get("alpha") == replacement and dictionary:get("beta") == extra)
assert(dictionary:has("alpha") == true and dictionary:has("missing") == false)
check.fails("expects a string name", function() dictionary:has(1) end)
local updated_keys = {}
for name in dictionary:keys() do updated_keys[#updated_keys + 1] = name end
assert(#updated_keys == 3 and updated_keys[1] == "alpha" and updated_keys[2] == "beta"
    and updated_keys[3] == "zeta")
check.fails("plain table", function() dictionary:update(nil) end)
check.fails("values must be tensors", function() dictionary:update({ bad = 1 }) end)
check.fails("expects a string name", function() dictionary:get(1) end)
local set_value = sm.tensor({ 11 }, { 1 })
assert(dictionary:set("gamma", set_value) == dictionary and dictionary:get("gamma") == set_value)
assert(dictionary:has("gamma") == true)
check.fails("nonempty string name", function() dictionary:set("", set_value) end)
check.fails("expects a tensor", function() dictionary:set("x", 1) end)
assert(dictionary:clear() == dictionary and #dictionary:parameters() == 0)
local clear_names = {}
for name in dictionary:keys() do clear_names[#clear_names + 1] = name end
assert(#clear_names == 0 and dictionary:has("gamma") == false)
local clear_seq = sm.nn.Sequential(sm.nn.Linear(2, 2, { seed = 1 }), sm.nn.Linear(2, 1, { seed = 2 }))
assert(clear_seq:clear() == clear_seq and #clear_seq.layers == 0 and #clear_seq:parameters() == 0)
assert(clear_seq:append(sm.nn.Linear(2, 2, { seed = 3 })) == clear_seq and #clear_seq.layers == 1)
local popped_layer = clear_seq:pop()
assert(popped_layer ~= nil and #clear_seq.layers == 0 and clear_seq:pop() == nil)
local pop_list = sm.nn.ModuleList({ sm.nn.Identity() })
local popped_module = pop_list:pop()
assert(popped_module ~= nil and pop_list[1] == nil and pop_list:pop() == nil)
local pop_params = sm.nn.ParameterList({ sm.ones({ 1 }) })
local popped_parameter = pop_params:pop()
assert(popped_parameter ~= nil and #pop_params:parameters() == 0 and pop_params:pop() == nil)
local setdefault = sm.nn.ParameterDict()
local default_parameter = sm.ones({ 1 })
assert(setdefault:setdefault("x", default_parameter) == default_parameter)
local other_parameter = sm.ones({ 2 })
assert(setdefault:setdefault("x", other_parameter) == default_parameter)
local module_default = sm.nn.ModuleDict()
local default_module = sm.nn.Identity()
assert(module_default:setdefault("m", default_module) == default_module)
assert(module_default:setdefault("m", sm.nn.Identity()) == default_module)
check.fails("expects a nonempty string name", function() setdefault:setdefault("", default_parameter) end)
check.fails("expects a tensor default", function() setdefault:setdefault("y", 1) end)
print("PASS dynamic container mutation/clear and ParameterDict iteration/set")
