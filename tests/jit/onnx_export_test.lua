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

    -- C2 movement/indexing composites and Pad/CumSum/Float64 export coverage.
    local vector = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device })
    local matrix = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device })
    local labels = sm.indices({ 1, 2, 3, 2 }, { 4 }, { device = device, dtype = "int64" })
    local sorted = sm.tensor({ 1, 2, 3, 4 }, { 4 }, { device = device })
    local indices = sm.indices({ 2, 1 }, { 2 }, { device = device, dtype = "int64" })
    local function assert_export(label, fn, examples, required)
        sm.export_onnx(path, fn, examples, { overwrite = true })
        local serialized = read()
        for _, text in ipairs(required or {}) do
            assert(serialized:find(text, 1, true), label .. " ONNX missing " .. text)
        end
        sm.export_onnx(path, fn, examples, { overwrite = true })
        assert(read() == serialized, label .. " ONNX export was not deterministic")
    end
    assert_export("tril", function(value) return sm.tril(value) end, { matrix }, { "Pad", "Concat" })
    assert_export("triu", function(value) return sm.triu(value) end, { matrix }, { "Pad", "Concat" })
    assert_export("roll", function(value) return sm.roll(value, 1, 1) end, { vector }, { "Concat" })
    assert_export("flip", function(value) return sm.flip(value, 1) end, { vector }, { "Concat" })
    assert_export("repeat_interleave", function(value) return sm.repeat_interleave(value, 2, 1) end,
        { vector }, { "Reshape", "Expand" })
    assert_export("index_select", function(value, ids) return sm.index_select(value, 1, ids) end,
        { matrix, indices }, { "GatherElements" })
    assert_export("pad", function(value) return value:pad({ { 0, 1 }, { 1, 0 } }, { value = 0 }) end,
        { matrix }, { "Pad" })
    assert_export("searchsorted", function(sequence, queries) return sm.searchsorted(sequence, queries) end,
        { sorted, sm.tensor({ 0.5, 2.5, 4.5 }, { 3 }, { device = device }) }, { "Less", "Cast" })
    assert_export("one_hot", function(value) return sm.one_hot(value, 4) end, { labels }, { "CumSum", "Equal" })
    assert_export("float64", function(value) return value * 2 + 1 end,
        { sm.tensor({ 1, 2 }, { 2 }, { device = device, dtype = "float64" }) }, { "Mul", "Add" })
    assert_export("trig_onnx", function(value) return sm.sin(value) + sm.atan(value) end,
        { sm.tensor({ 0.2, -0.3 }, { 2 }, { device = device }) }, { "Sin", "Atan" })
    assert_export("erfc_onnx", function(value) return sm.erfc(value) end,
        { sm.tensor({ 0.2, 1.2 }, { 2 }, { device = device }) }, { "Erf", "Sub" })
    assert_export("exp2_onnx", function(value) return sm.exp2(value) end,
        { sm.tensor({ 1, 2 }, { 2 }, { device = device }) }, { "Pow" })
    assert_export("fmax_fmin_onnx", function(left, right)
        return sm.fmax(left, right) + sm.fmin(left, right)
    end, { sm.tensor({ 1, 2 }, { 2 }, { device = device }),
        sm.tensor({ 2, 1 }, { 2 }, { device = device }) }, { "IsNaN", "Max", "Min", "Where" })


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
print("PASS " .. device .. " ONNX metadata, deterministic export, embedded parameters, C2/composite ops, float64, and atomic write rejection")
