-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local first = sm.nn.Linear(2, 2, { seed = 1 })
local second = sm.nn.Linear(2, 1, { seed = 2 })
local dictionary = sm.nn.ModuleDict({ zeta = first, alpha = second })
assert(dictionary.alpha == second and dictionary.zeta == first)
assert(dictionary:get("alpha") == second and dictionary:get("missing") == nil)
assert(dictionary:has("alpha") == true and dictionary:has("missing") == false)
local keys = {}
for name in dictionary:keys() do keys[#keys + 1] = name end
assert(#keys == 2 and keys[1] == "alpha" and keys[2] == "zeta")
local values = {}
for value in dictionary:values() do values[#values + 1] = value end
assert(values[1] == second and values[2] == first)
local items = {}
for name, value in dictionary:items() do items[#items + 1] = { name = name, value = value } end
assert(items[1].name == "alpha" and items[1].value == second)
assert(#dictionary:parameters() == 4)
local third = sm.nn.Linear(2, 3, { seed = 3 })
assert(dictionary:set("beta", third) == dictionary and dictionary:get("beta") == third)
local replacement = sm.nn.Linear(2, 1, { seed = 4 })
assert(dictionary:set("alpha", replacement) == dictionary and dictionary:get("alpha") == replacement)
assert(#dictionary:parameters() == 6)
assert(dictionary:update({ delta = sm.nn.Identity() }) == dictionary and dictionary:get("delta") ~= nil)
local delta_before = dictionary:get("delta")
assert(dictionary:swap("alpha", "delta") == dictionary and dictionary:get("delta") == replacement
    and dictionary:get("alpha") == delta_before)
check.fails("source does not exist", function() dictionary:swap("missing", "alpha") end)
local existing = dictionary:setdefault("alpha", sm.nn.Identity())
assert(existing == delta_before)
local created = sm.nn.Identity()
assert(dictionary:setdefault("omega", created) == created and dictionary:get("omega") == created)
local popped_zeta = dictionary:pop("late")
assert(popped_zeta == nil)
assert(dictionary:set("late", sm.nn.Identity()) == dictionary)
assert(dictionary:pop("late") ~= nil and dictionary:has("late") == false)
local removed = dictionary:remove("zeta")
assert(removed == first and dictionary:has("zeta") == false and dictionary:remove("missing") == nil)
assert(dictionary:clear() == dictionary and #dictionary:parameters() == 0)
local cleared = {}
for name in dictionary:keys() do cleared[#cleared + 1] = name end
assert(#cleared == 0)
check.fails("not callable", function() dictionary(sm.ones({ 2 })) end)
check.fails("nonempty strings without dots", function() sm.nn.ModuleDict({ [""] = first }) end)
check.fails("without dots", function() dictionary:set("a.b", first) end)
check.fails("values must be modules", function() dictionary:set("bad", 1) end)
check.fails("would create a module cycle", function()
    local container = sm.nn.ModuleDict({ child = sm.nn.Identity() })
    container:set("injected", container)
end)
check.fails("expects a string name", function() dictionary:get(1) end)
print("PASS ModuleDict container lookup/mutation/removal/clear and validation")
