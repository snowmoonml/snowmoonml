-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")
local shape = require("snowmoon.ops.composites.shape")
local tensor = require("snowmoon.core.tensor")

local container = {}

local function is_module(value)
    return type(value) == "table" and type(value.parameters) == "function" and rawget(value, "forward") ~= nil
end

local function dense_modules(list, label)
    assert(type(list) == "table", label .. " expects module arguments")
    local count, length = 0, #list
    for index in next, list do
        assert(type(index) == "number" and index >= 1 and index <= length and index % 1 == 0,
            label .. " expects a dense array of modules")
        assert(is_module(list[index]), label .. " expects module arguments")
        count = count + 1
    end
    assert(count == length, label .. " expects a dense array of modules")
    return list
end

local function insert_sequential(self, index, layer)
    assert(type(index) == "number" and index >= 1 and index < 2^53 and index % 1 == 0,
        "Sequential insert index must be a positive exact integer")
    assert(index <= #self.layers + 1, "Sequential insert index is out of range")
    assert(is_module(layer), "Sequential insert expects a module")
    local layers = {}
    for position = 1, #self.layers do layers[position] = self.layers[position] end
    table.insert(layers, index, layer)
    self:clear()
    for _, entry in ipairs(layers) do self:append(entry) end
    return self
end

local function swap_sequential(self, first, second)
    assert(type(first) == "number" and first >= 1 and first < 2^53 and first % 1 == 0
        and type(second) == "number" and second >= 1 and second < 2^53 and second % 1 == 0,
        "Sequential swap indices must be positive exact integers")
    assert(first <= #self.layers and second <= #self.layers, "Sequential swap index is out of range")
    local layers = {}
    for position = 1, #self.layers do layers[position] = self.layers[position] end
    layers[first], layers[second] = layers[second], layers[first]
    self:clear()
    for _, entry in ipairs(layers) do self:append(entry) end
    return self
end

local function replace_sequential(self, index, layer)
    assert(type(index) == "number" and index >= 1 and index < 2^53 and index % 1 == 0,
        "Sequential replace index must be a positive exact integer")
    assert(index <= #self.layers, "Sequential replace index is out of range")
    assert(is_module(layer), "Sequential replace expects a module")
    local layers = {}
    for position = 1, #self.layers do layers[position] = self.layers[position] end
    layers[index] = layer
    self:clear()
    for _, entry in ipairs(layers) do self:append(entry) end
    return self
end

local function remove_sequential(self, index)
    assert(type(index) == "number" and index >= 1 and index < 2^53 and index % 1 == 0,
        "Sequential remove index must be a positive exact integer")
    assert(index <= #self.layers, "Sequential remove index is out of range")
    local removed = self.layers[index]
    local remaining = {}
    for position = 1, #self.layers do
        if position ~= index then remaining[#remaining + 1] = self.layers[position] end
    end
    self:clear()
    for _, layer in ipairs(remaining) do self:append(layer) end
    return removed
end

local function clear_sequential(self)
    capture.require_eager("clearing a Sequential")
    replay.reject("clearing a Sequential")
    local names = {}
    for _, entry in ipairs(self._children) do names[#names + 1] = entry.name end
    for _, name in ipairs(names) do self:remove_module(name) end
    for index = #self.layers, 1, -1 do self.layers[index] = nil end
    return self
end

local function sequential_forward(self, input)
    local output = input
    for index = 1, #self.layers do
        output = self.layers[index](output)
    end
    return output
end

local function identity_forward(_, input)
    return input
end

local function flatten_forward(self, input)
    local rank = #input:shape()
    if self.start_axis == nil and rank <= 1 then return input end
    return shape.flatten(input, self.start_axis or 2, self.end_axis)
end

local function module_list_forward()
    error("ModuleList is not callable; index its layers instead", 2)
end

local function append_sequential(self, layer)
    assert(is_module(layer), "Sequential append expects a module")
    local index = #self.layers + 1
    self:register_module(tostring(index), layer)
    self.layers[index] = layer
    return self
end

local function pop_sequential(self)
    local index = #self.layers
    if index == 0 then return nil end
    local layer = self.layers[index]
    self.layers[index] = nil
    self:remove_module(tostring(index))
    return layer
end

local function extend_sequential(self, ...)
    local inputs = { ... }
    if #inputs == 1 and type(inputs[1]) == "table" and not is_module(inputs[1]) then
        inputs = inputs[1]
    end
    inputs = dense_modules(inputs, "Sequential")
    local copy = {}
    for index = 1, #inputs do copy[index] = inputs[index] end
    for index = 1, #copy do append_sequential(self, copy[index]) end
    return self
end

function container.Sequential(...)
    local layers = { ... }
    if #layers == 1 and type(layers[1]) == "table" and not is_module(layers[1]) then
        layers = layers[1]
    end
    layers = dense_modules(layers, "Sequential")
    local copy = {}
    for index = 1, #layers do copy[index] = layers[index] end
    local model = Module(sequential_forward)
    for index = 1, #copy do model:register_module(tostring(index), copy[index]) end
    model.layers = copy
    rawset(model, "append", append_sequential)
    rawset(model, "extend", extend_sequential)
    rawset(model, "clear", clear_sequential)
    rawset(model, "pop", pop_sequential)
    rawset(model, "remove", remove_sequential)
    rawset(model, "insert", insert_sequential)
    rawset(model, "replace", replace_sequential)
    rawset(model, "swap", swap_sequential)
    return model
end

function container.Identity()
    return Module(identity_forward)
end

local function append_module_list(self, layer)
    assert(is_module(layer), "ModuleList append expects a module")
    local index = (rawget(self, "_container_count") or 0) + 1
    self:register_module(tostring(index), layer)
    rawset(self, index, layer)
    rawset(self, "_container_count", index)
    return self
end

local function pop_module_list(self)
    local index = rawget(self, "_container_count") or 0
    if index == 0 then return nil end
    local layer = rawget(self, index)
    self:remove_module(tostring(index))
    rawset(self, index, nil)
    rawset(self, "_container_count", index - 1)
    return layer
end

local function extend_module_list(self, ...)
    local inputs = { ... }
    if #inputs == 1 and type(inputs[1]) == "table" and not is_module(inputs[1]) then
        inputs = inputs[1]
    end
    inputs = dense_modules(inputs, "ModuleList")
    local copy = {}
    for index = 1, #inputs do copy[index] = inputs[index] end
    for index = 1, #copy do append_module_list(self, copy[index]) end
    return self
end

local function insert_module_list(self, index, layer)
    local count = rawget(self, "_container_count") or 0
    assert(type(index) == "number" and index >= 1 and index < 2^53 and index % 1 == 0,
        "ModuleList insert index must be a positive exact integer")
    assert(index <= count + 1, "ModuleList insert index is out of range")
    assert(is_module(layer), "ModuleList insert expects a module")
    local layers = {}
    for position = 1, count do layers[position] = rawget(self, position) end
    table.insert(layers, index, layer)
    self:clear()
    for _, entry in ipairs(layers) do self:append(entry) end
    return self
end

local function swap_module_list(self, first, second)
    local count = rawget(self, "_container_count") or 0
    assert(type(first) == "number" and first >= 1 and first < 2^53 and first % 1 == 0
        and type(second) == "number" and second >= 1 and second < 2^53 and second % 1 == 0,
        "ModuleList swap indices must be positive exact integers")
    assert(first <= count and second <= count, "ModuleList swap index is out of range")
    local layers = {}
    for position = 1, count do layers[position] = rawget(self, position) end
    layers[first], layers[second] = layers[second], layers[first]
    self:clear()
    for _, entry in ipairs(layers) do self:append(entry) end
    return self
end

local function replace_module_list(self, index, layer)
    local count = rawget(self, "_container_count") or 0
    assert(type(index) == "number" and index >= 1 and index < 2^53 and index % 1 == 0,
        "ModuleList replace index must be a positive exact integer")
    assert(index <= count, "ModuleList replace index is out of range")
    assert(is_module(layer), "ModuleList replace expects a module")
    local layers = {}
    for position = 1, count do layers[position] = rawget(self, position) end
    layers[index] = layer
    self:clear()
    for _, entry in ipairs(layers) do self:append(entry) end
    return self
end

local function remove_module_list(self, index)
    local count = rawget(self, "_container_count") or 0
    assert(type(index) == "number" and index >= 1 and index < 2^53 and index % 1 == 0,
        "ModuleList remove index must be a positive exact integer")
    assert(index <= count, "ModuleList remove index is out of range")
    local removed = rawget(self, index)
    local remaining = {}
    for position = 1, count do
        if position ~= index then remaining[#remaining + 1] = rawget(self, position) end
    end
    self:clear()
    for _, layer in ipairs(remaining) do self:append(layer) end
    return removed
end

local function clear_module_list(self)
    capture.require_eager("clearing a ModuleList")
    replay.reject("clearing a ModuleList")
    local names = {}
    for _, entry in ipairs(self._children) do names[#names + 1] = entry.name end
    for _, name in ipairs(names) do self:remove_module(name) end
    for index = 1, rawget(self, "_container_count") or 0 do rawset(self, index, nil) end
    rawset(self, "_container_count", 0)
    return self
end

function container.ModuleList(...)
    local layers = { ... }
    if #layers == 1 and type(layers[1]) == "table" and not is_module(layers[1]) then
        layers = layers[1]
    end
    layers = dense_modules(layers, "ModuleList")
    local list = Module(module_list_forward)
    for index = 1, #layers do
        local layer = layers[index]
        list:register_module(tostring(index), layer)
        rawset(list, index, layer)
    end
    rawset(list, "_container_count", #layers)
    rawset(list, "append", append_module_list)
    rawset(list, "extend", extend_module_list)
    rawset(list, "clear", clear_module_list)
    rawset(list, "pop", pop_module_list)
    rawset(list, "remove", remove_module_list)
    rawset(list, "insert", insert_module_list)
    rawset(list, "replace", replace_module_list)
    rawset(list, "swap", swap_module_list)
    return list
end

function container.Flatten(start_axis, end_axis)
    if start_axis ~= nil then
        assert(type(start_axis) == "number" and start_axis % 1 == 0, "Flatten start_axis must be an integer")
    end
    if end_axis ~= nil then
        assert(type(end_axis) == "number" and end_axis % 1 == 0, "Flatten end_axis must be an integer")
    end
    local layer = Module(flatten_forward)
    layer.start_axis, layer.end_axis = start_axis, end_axis
    return layer
end

local function is_tensor(value) return tensor.state(value) ~= nil end

local function parameter_list_forward()
    error("ParameterList is not callable; index its parameters instead", 2)
end

local function module_dict_forward()
    error("ModuleDict is not callable; index its modules instead", 2)
end

local function contains_module(root, target, seen)
    if root == target then return true end
    seen = seen or {}
    if seen[root] then return false end
    seen[root] = true
    for _, entry in ipairs(root._children) do
        if contains_module(entry.value, target, seen) then return true end
    end
    return false
end

local function module_dict_names(self)
    return rawget(self, "_module_names") or {}
end

local function module_dict_keys(self)
    local names, index = module_dict_names(self), 0
    return function()
        index = index + 1
        return names[index]
    end
end

local function module_dict_values(self)
    local names, index = module_dict_names(self), 0
    return function()
        index = index + 1
        local name = names[index]
        if name ~= nil then return rawget(self, name) end
    end
end

local function module_dict_items(self)
    local names, index = module_dict_names(self), 0
    return function()
        index = index + 1
        local name = names[index]
        if name ~= nil then return name, rawget(self, name) end
    end
end

local function module_dict_get(self, name)
    assert(type(name) == "string", "ModuleDict get expects a string name")
    return rawget(self, name)
end

local function module_dict_has(self, name)
    assert(type(name) == "string", "ModuleDict has expects a string name")
    return rawget(self, name) ~= nil
end

local function module_dict_set_entry(self, name, child)
    assert(is_module(child), "ModuleDict values must be modules")
    assert(not contains_module(child, self), "ModuleDict entry would create a module cycle")
    local existing
    for _, entry in ipairs(self._children) do
        if entry.name == name then existing = entry break end
    end
    if existing then
        existing.value = child
        self._members[name] = child
        self._jit_revision = (self._jit_revision or 0) + 1
        rawset(self, name, child)
    else
        self:register_module(name, child)
        rawset(self, name, child)
    end
end

local function module_dict_refresh_names(self)
    local set = {}
    for _, existing in ipairs(module_dict_names(self)) do set[existing] = true end
    for _, entry in ipairs(self._children) do set[entry.name] = true end
    local merged = {}
    for name in pairs(set) do
        if rawget(self, name) ~= nil then merged[#merged + 1] = name end
    end
    table.sort(merged)
    rawset(self, "_module_names", merged)
end

local function module_dict_update(self, options)
    assert(type(options) == "table" and getmetatable(options) == nil,
        "ModuleDict update expects a plain table of modules")
    local entries = {}
    for name, value in pairs(options) do
        assert(type(name) == "string" and name ~= "" and not name:find(".", 1, true),
            "ModuleDict names must be nonempty strings without dots")
        assert(is_module(value), "ModuleDict values must be modules")
        entries[#entries + 1] = { name = name, value = value }
    end
    table.sort(entries, function(a, b) return a.name < b.name end)
    for _, entry in ipairs(entries) do
        assert(not contains_module(entry.value, self), "ModuleDict entry would create a module cycle")
    end
    for _, entry in ipairs(entries) do module_dict_set_entry(self, entry.name, entry.value) end
    module_dict_refresh_names(self)
    return self
end

local function module_dict_rename(self, old_name, new_name)
    assert(type(old_name) == "string" and type(new_name) == "string"
        and old_name ~= "" and new_name ~= "" and not old_name:find(".", 1, true)
        and not new_name:find(".", 1, true), "ModuleDict rename expects nonempty dotted-free names")
    if old_name == new_name then return self end
    assert(rawget(self, old_name) ~= nil, "ModuleDict rename source does not exist")
    assert(rawget(self, new_name) == nil, "ModuleDict rename target already exists")
    for _, entry in ipairs(self._children) do
        if entry.name == old_name then entry.name = new_name break end
    end
    local value = rawget(self, old_name)
    self._members[old_name] = nil
    self._members[new_name] = value
    rawset(self, old_name, nil)
    rawset(self, new_name, value)
    self._jit_revision = (self._jit_revision or 0) + 1
    local names = {}
    for _, existing in ipairs(module_dict_names(self)) do
        names[#names + 1] = existing == old_name and new_name or existing
    end
    table.sort(names)
    rawset(self, "_module_names", names)
    return self
end

local function module_dict_swap(self, first, second)
    assert(type(first) == "string" and type(second) == "string",
        "ModuleDict swap expects string names")
    local first_value, second_value = rawget(self, first), rawget(self, second)
    assert(first_value ~= nil, "ModuleDict swap source does not exist")
    assert(second_value ~= nil, "ModuleDict swap target does not exist")
    if first == second then return self end
    for _, entry in ipairs(self._children) do
        if entry.name == first then entry.value = second_value
        elseif entry.name == second then entry.value = first_value end
    end
    self._members[first], self._members[second] = second_value, first_value
    rawset(self, first, second_value)
    rawset(self, second, first_value)
    self._jit_revision = (self._jit_revision or 0) + 1
    return self
end

local function module_dict_pop(self, name)
    assert(type(name) == "string", "ModuleDict pop expects a string name")
    return self:remove(name)
end

local function module_dict_setdefault(self, name, default)
    assert(type(name) == "string" and name ~= "" and not name:find(".", 1, true),
        "ModuleDict setdefault expects a nonempty string name without dots")
    local existing = rawget(self, name)
    if existing ~= nil then return existing end
    self:set(name, default)
    return default
end

local function module_dict_set(self, name, child)
    assert(type(name) == "string" and name ~= "" and not name:find(".", 1, true),
        "ModuleDict set expects a nonempty string name without dots")
    return module_dict_update(self, { [name] = child })
end

local function module_dict_remove(self, name)
    assert(type(name) == "string", "ModuleDict remove expects a string name")
    local removed = self:remove_module(name)
    if removed == nil then return nil end
    local names = {}
    for _, existing in ipairs(module_dict_names(self)) do
        if existing ~= name then names[#names + 1] = existing end
    end
    rawset(self, "_module_names", names)
    return removed
end

local function module_dict_clear(self)
    capture.require_eager("clearing a ModuleDict")
    replay.reject("clearing a ModuleDict")
    local names = {}
    for _, existing in ipairs(module_dict_names(self)) do names[#names + 1] = existing end
    for _, name in ipairs(names) do self:remove(name) end
    return self
end

local function parameter_dict_forward()
    error("ParameterDict is not callable; index its parameters instead", 2)
end

local function append_parameter_list(self, value)
    assert(is_tensor(value), "ParameterList append expects a tensor")
    local index = (rawget(self, "_container_count") or 0) + 1
    self:register_parameter(tostring(index), value)
    rawset(self, index, value)
    rawset(self, "_container_count", index)
    return self
end

local function pop_parameter_list(self)
    local index = rawget(self, "_container_count") or 0
    if index == 0 then return nil end
    local value = rawget(self, index)
    self:remove_parameter(tostring(index))
    rawset(self, index, nil)
    rawset(self, "_container_count", index - 1)
    return value
end

local function extend_parameter_list(self, ...)
    local inputs = { ... }
    if #inputs == 1 and type(inputs[1]) == "table" and not is_tensor(inputs[1]) then
        inputs = inputs[1]
    end
    assert(type(inputs) == "table", "ParameterList expects tensor arguments")
    local count, length = 0, #inputs
    for index in next, inputs do
        assert(type(index) == "number" and index >= 1 and index <= length and index % 1 == 0,
            "ParameterList expects a dense array of tensors")
        assert(is_tensor(inputs[index]), "ParameterList expects tensor arguments")
        count = count + 1
    end
    assert(count == length, "ParameterList expects a dense array of tensors")
    local copy = {}
    for index = 1, #inputs do copy[index] = inputs[index] end
    for index = 1, #copy do append_parameter_list(self, copy[index]) end
    return self
end

local function insert_parameter_list(self, index, parameter)
    local count = rawget(self, "_container_count") or 0
    assert(type(index) == "number" and index >= 1 and index < 2^53 and index % 1 == 0,
        "ParameterList insert index must be a positive exact integer")
    assert(index <= count + 1, "ParameterList insert index is out of range")
    assert(is_tensor(parameter), "ParameterList insert expects a tensor")
    local parameters = {}
    for position = 1, count do parameters[position] = rawget(self, position) end
    table.insert(parameters, index, parameter)
    self:clear()
    for _, entry in ipairs(parameters) do self:append(entry) end
    return self
end

local function swap_parameter_list(self, first, second)
    local count = rawget(self, "_container_count") or 0
    assert(type(first) == "number" and first >= 1 and first < 2^53 and first % 1 == 0
        and type(second) == "number" and second >= 1 and second < 2^53 and second % 1 == 0,
        "ParameterList swap indices must be positive exact integers")
    assert(first <= count and second <= count, "ParameterList swap index is out of range")
    local parameters = {}
    for position = 1, count do parameters[position] = rawget(self, position) end
    parameters[first], parameters[second] = parameters[second], parameters[first]
    self:clear()
    for _, entry in ipairs(parameters) do self:append(entry) end
    return self
end

local function replace_parameter_list(self, index, parameter)
    local count = rawget(self, "_container_count") or 0
    assert(type(index) == "number" and index >= 1 and index < 2^53 and index % 1 == 0,
        "ParameterList replace index must be a positive exact integer")
    assert(index <= count, "ParameterList replace index is out of range")
    assert(is_tensor(parameter), "ParameterList replace expects a tensor")
    local parameters = {}
    for position = 1, count do parameters[position] = rawget(self, position) end
    parameters[index] = parameter
    self:clear()
    for _, entry in ipairs(parameters) do self:append(entry) end
    return self
end

local function remove_parameter_list(self, index)
    local count = rawget(self, "_container_count") or 0
    assert(type(index) == "number" and index >= 1 and index < 2^53 and index % 1 == 0,
        "ParameterList remove index must be a positive exact integer")
    assert(index <= count, "ParameterList remove index is out of range")
    local removed = rawget(self, index)
    local remaining = {}
    for position = 1, count do
        if position ~= index then remaining[#remaining + 1] = rawget(self, position) end
    end
    self:clear()
    for _, parameter in ipairs(remaining) do self:append(parameter) end
    return removed
end

local function clear_parameter_list(self)
    capture.require_eager("clearing a ParameterList")
    replay.reject("clearing a ParameterList")
    local names = {}
    for _, entry in ipairs(self._parameters) do names[#names + 1] = entry.name end
    for _, name in ipairs(names) do self:remove_parameter(name) end
    for index = 1, rawget(self, "_container_count") or 0 do rawset(self, index, nil) end
    rawset(self, "_container_count", 0)
    return self
end

function container.ModuleDict(options)
    if options == nil then options = {} end
    assert(type(options) == "table" and getmetatable(options) == nil,
        "ModuleDict expects a plain table of modules")
    local dictionary = Module(module_dict_forward)
    local names = {}
    for name, value in pairs(options) do
        assert(type(name) == "string" and name ~= "" and not name:find(".", 1, true),
            "ModuleDict names must be nonempty strings without dots")
        assert(is_module(value), "ModuleDict values must be modules")
        names[#names + 1] = name
    end
    table.sort(names)
    rawset(dictionary, "_module_names", {})
    rawset(dictionary, "keys", module_dict_keys)
    rawset(dictionary, "values", module_dict_values)
    rawset(dictionary, "items", module_dict_items)
    rawset(dictionary, "get", module_dict_get)
    rawset(dictionary, "has", module_dict_has)
    rawset(dictionary, "set", module_dict_set)
    rawset(dictionary, "setdefault", module_dict_setdefault)
    rawset(dictionary, "remove", module_dict_remove)
    rawset(dictionary, "pop", module_dict_pop)
    rawset(dictionary, "swap", module_dict_swap)
    rawset(dictionary, "rename", module_dict_rename)
    rawset(dictionary, "clear", module_dict_clear)
    rawset(dictionary, "update", module_dict_update)
    for _, name in ipairs(names) do module_dict_set_entry(dictionary, name, options[name]) end
    rawset(dictionary, "_module_names", names)
    return dictionary
end

function container.ParameterList(...)
    local parameters = { ... }
    if #parameters == 1 and type(parameters[1]) == "table" and not is_tensor(parameters[1]) then
        parameters = parameters[1]
    end
    assert(type(parameters) == "table", "ParameterList expects tensor arguments")
    local count, length = 0, #parameters
    for index in next, parameters do
        assert(type(index) == "number" and index >= 1 and index <= length and index % 1 == 0,
            "ParameterList expects a dense array of tensors")
        assert(is_tensor(parameters[index]), "ParameterList expects tensor arguments")
        count = count + 1
    end
    assert(count == length, "ParameterList expects a dense array of tensors")
    local list = Module(parameter_list_forward)
    for index = 1, #parameters do
        local value = parameters[index]
        list:register_parameter(tostring(index), value)
        rawset(list, index, value)
    end
    rawset(list, "_container_count", #parameters)
    rawset(list, "append", append_parameter_list)
    rawset(list, "extend", extend_parameter_list)
    rawset(list, "clear", clear_parameter_list)
    rawset(list, "pop", pop_parameter_list)
    rawset(list, "remove", remove_parameter_list)
    rawset(list, "insert", insert_parameter_list)
    rawset(list, "replace", replace_parameter_list)
    rawset(list, "swap", swap_parameter_list)
    return list
end

local function parameter_dict_keys(self)
    local names = rawget(self, "_parameter_names") or {}
    local index = 0
    return function()
        index = index + 1
        return names[index]
    end
end

local function parameter_dict_values(self)
    local names = rawget(self, "_parameter_names") or {}
    local index = 0
    return function()
        index = index + 1
        local name = names[index]
        if name ~= nil then return rawget(self, name) end
    end
end

local function parameter_dict_items(self)
    local names = rawget(self, "_parameter_names") or {}
    local index = 0
    return function()
        index = index + 1
        local name = names[index]
        if name ~= nil then return name, rawget(self, name) end
    end
end

local function parameter_dict_get(self, name)
    assert(type(name) == "string", "ParameterDict get expects a string name")
    return rawget(self, name)
end

local function parameter_dict_has(self, name)
    assert(type(name) == "string", "ParameterDict has expects a string name")
    return rawget(self, name) ~= nil
end

local function parameter_dict_remove(self, name)
    assert(type(name) == "string", "ParameterDict remove expects a string name")
    local removed = self:remove_parameter(name)
    if removed == nil then return nil end
    local names = {}
    for _, existing in ipairs(rawget(self, "_parameter_names") or {}) do
        if existing ~= name then names[#names + 1] = existing end
    end
    rawset(self, "_parameter_names", names)
    return removed
end

local function parameter_dict_clear(self)
    capture.require_eager("clearing a ParameterDict")
    replay.reject("clearing a ParameterDict")
    local names = rawget(self, "_parameter_names") or {}
    local copy = {}
    for _, name in ipairs(names) do copy[#copy + 1] = name end
    for _, name in ipairs(copy) do self:remove(name) end
    return self
end

local function parameter_dict_rename(self, old_name, new_name)
    assert(type(old_name) == "string" and type(new_name) == "string"
        and old_name ~= "" and new_name ~= "" and not old_name:find(".", 1, true)
        and not new_name:find(".", 1, true), "ParameterDict rename expects nonempty dotted-free names")
    if old_name == new_name then return self end
    assert(rawget(self, old_name) ~= nil, "ParameterDict rename source does not exist")
    assert(rawget(self, new_name) == nil, "ParameterDict rename target already exists")
    for _, entry in ipairs(self._parameters) do
        if entry.name == old_name then entry.name = new_name break end
    end
    local value = rawget(self, old_name)
    self._members[old_name] = nil
    self._members[new_name] = value
    rawset(self, old_name, nil)
    rawset(self, new_name, value)
    self._jit_revision = (self._jit_revision or 0) + 1
    local names = {}
    for _, existing in ipairs(rawget(self, "_parameter_names") or {}) do
        names[#names + 1] = existing == old_name and new_name or existing
    end
    table.sort(names)
    rawset(self, "_parameter_names", names)
    return self
end

local function parameter_dict_pop(self, name)
    assert(type(name) == "string", "ParameterDict pop expects a string name")
    return self:remove(name)
end

local function parameter_dict_swap(self, first, second)
    assert(type(first) == "string" and type(second) == "string",
        "ParameterDict swap expects string names")
    local first_value, second_value = rawget(self, first), rawget(self, second)
    assert(first_value ~= nil, "ParameterDict swap source does not exist")
    assert(second_value ~= nil, "ParameterDict swap target does not exist")
    if first == second then return self end
    for _, entry in ipairs(self._parameters) do
        if entry.name == first then entry.value = second_value
        elseif entry.name == second then entry.value = first_value end
    end
    self._members[first], self._members[second] = second_value, first_value
    rawset(self, first, second_value)
    rawset(self, second, first_value)
    self._jit_revision = (self._jit_revision or 0) + 1
    return self
end

local function parameter_dict_setdefault(self, name, default)
    assert(type(name) == "string" and name ~= "", "ParameterDict setdefault expects a nonempty string name")
    local existing = rawget(self, name)
    if existing ~= nil then return existing end
    assert(is_tensor(default), "ParameterDict setdefault expects a tensor default")
    self:set(name, default)
    return default
end

local function parameter_dict_set(self, name, value)
    assert(type(name) == "string" and name ~= "", "ParameterDict set expects a nonempty string name")
    assert(is_tensor(value), "ParameterDict set expects a tensor")
    self:update({ [name] = value })
    return self
end

local function parameter_dict_update(self, options)
    assert(type(options) == "table" and getmetatable(options) == nil,
        "ParameterDict update expects a plain table of tensors")
    local entries, names, seen = {}, {}, {}
    for name, value in pairs(options) do
        assert(type(name) == "string" and name ~= "", "ParameterDict names must be nonempty strings")
        assert(is_tensor(value), "ParameterDict values must be tensors")
        seen[name] = value
        names[#names + 1] = name
    end
    for name, value in pairs(seen) do entries[#entries + 1] = { name = name, value = value } end
    table.sort(entries, function(a, b) return a.name < b.name end)
    for _, entry in ipairs(entries) do
        local existing_entry
        for _, parameter_entry in ipairs(self._parameters) do
            if parameter_entry.name == entry.name then existing_entry = parameter_entry break end
        end
        if existing_entry then
            existing_entry.value = entry.value
            self._members[entry.name] = entry.value
            self._jit_revision = (self._jit_revision or 0) + 1
            rawset(self, entry.name, entry.value)
        else
            self:register_parameter(entry.name, entry.value)
            rawset(self, entry.name, entry.value)
        end
    end
    local existing = rawget(self, "_parameter_names") or {}
    local by_name = {}
    for _, name in ipairs(existing) do by_name[name] = true end
    for _, name in ipairs(names) do by_name[name] = true end
    local merged = {}
    for name in pairs(by_name) do merged[#merged + 1] = name end
    table.sort(merged)
    rawset(self, "_parameter_names", merged)
    return self
end

function container.ParameterDict(options)
    if options == nil then options = {} end
    assert(type(options) == "table" and getmetatable(options) == nil,
        "ParameterDict expects a plain table of tensors")
    local dictionary = Module(parameter_dict_forward)
    local names = {}
    for name, value in pairs(options) do
        assert(type(name) == "string" and name ~= "", "ParameterDict names must be nonempty strings")
        assert(is_tensor(value), "ParameterDict values must be tensors")
        names[#names + 1] = name
    end
    table.sort(names)
    for _, name in ipairs(names) do
        dictionary:register_parameter(name, options[name])
        rawset(dictionary, name, options[name])
    end
    rawset(dictionary, "_parameter_names", names)
    rawset(dictionary, "keys", parameter_dict_keys)
    rawset(dictionary, "values", parameter_dict_values)
    rawset(dictionary, "items", parameter_dict_items)
    rawset(dictionary, "get", parameter_dict_get)
    rawset(dictionary, "has", parameter_dict_has)
    rawset(dictionary, "remove", parameter_dict_remove)
    rawset(dictionary, "pop", parameter_dict_pop)
    rawset(dictionary, "rename", parameter_dict_rename)
    rawset(dictionary, "clear", parameter_dict_clear)
    rawset(dictionary, "set", parameter_dict_set)
    rawset(dictionary, "setdefault", parameter_dict_setdefault)
    rawset(dictionary, "swap", parameter_dict_swap)
    rawset(dictionary, "update", parameter_dict_update)
    return dictionary
end

return container
