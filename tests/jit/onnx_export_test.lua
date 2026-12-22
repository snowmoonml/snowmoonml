-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local files = require("snowmoon.core.checkpoint_file")
local bytes = require("snowmoon.core.tensor_bytes")

local device, directory = arg[1] or "cpu", arg[2]
local base = not directory and os.tmpname()
local path = directory and directory .. "/model.onnx" or base .. ".onnx"
local linear = sm.nn.Linear(3, 2, { seed = 7, device = device })
local relu = sm.nn.ReLU()
local function classify(_, features, bias)
    local output = relu(linear(features) + bias)
    local probabilities = sm.nn.softmax(output, 2)
    return probabilities, output:slice(1, 1, 2):transpose(1, 2):sum({ 2 }, true):reshape({ 2 })
end
local model = sm.nn.Module(classify):register_module("linear", linear):register_module("relu", relu)
local x = sm.tensor({ 1, -1, 2, 2, 0, 1, 0, 2, -1 }, { 3, 3 }, { device = device }):transpose(1, 2)
local bias = sm.tensor({ 0.25, -0.5 }, { 1, 2 }, { device = device })
local inputs = { x, bias }
local names = { input_names = { "features", "bias" }, output_names = { "probabilities", "hidden_sum" } }

local function read() return files.with_file(path, "rb", function(file) return file:read("*a") end) end

local ok, err = pcall(function()
    sm.export_onnx(path, model, inputs, names)
    local saved = read()
    assert(saved:find("MatMul", 1, true) and saved:find("Softmax", 1, true) and saved:find("features", 1, true))
    check.fails("already exists", function() sm.export_onnx(path, model, inputs) end)
    check.fails("does not support Snowmoon op expm1", function()
        sm.export_onnx(path, function(value) return value:expm1() end, { x }, { overwrite = true })
    end)
    check.fails("reading tensor values", function()
        sm.export_onnx(path, function(value) return value + value:get(1, 1) end, { x }, { overwrite = true })
    end)
    check.fails("in-place", function()
        sm.export_onnx(path, function(value) return value:add_(1) end, { x }, { overwrite = true })
    end)
    check.fails("duplicate ONNX value name", function()
        sm.export_onnx(path, model, inputs, { overwrite = true, input_names = { "x", "x" } })
    end)
    check.fails("distinct tensor objects", function() sm.export_onnx(path, model, { x, x }, { overwrite = true }) end)
    assert(read() == saved, "a failed export replaced the existing model")
    names.overwrite = true
    sm.export_onnx(path, model, inputs, names)
    assert(read() == saved, "identical export changed the serialized graph")

    if directory then
        local outputs = { sm.no_grad(model.forward, model, x, bias) }
        for _, group in ipairs({ { "input", inputs }, { "output", outputs } }) do
            for i, value in ipairs(group[2]) do
                files.with_file(directory .. "/" .. group[1] .. i .. ".bin", "wb", function(file) bytes.write(file, value) end)
            end
        end
    end
end)
if base then os.remove(path); os.remove(base) end
assert(ok, err)
print("PASS " .. device .. " ONNX metadata, deterministic export, embedded parameters, and atomic write rejection")
