-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local shape = require("snowmoon.ops.composites.shape")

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
    return model
end

function container.Identity()
    return Module(identity_forward)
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

return container
