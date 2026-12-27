-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")
local device = require("snowmoon.core.device")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local range = require("snowmoon.core.range")
local storage = require("snowmoon.core.storage")

local tensor = {}
local methods = {}
local views = setmetatable({}, { __mode = "k" })
local metatable = { __index = methods, __metatable = "snowmoon tensor" }
local symbolic_metatable = {
    __metatable = "snowmoon tensor",
    __index = function(_, key)
        assert(key ~= "grad", "reading gradients is unavailable inside sm.jit")
        return methods[key]
    end,
    __newindex = function()
        error("in-place tensor writes are unavailable inside sm.jit", 2)
    end,
}

local function view(buffer, shape, strides, offset, count)
    local result = setmetatable({}, buffer.symbolic and symbolic_metatable or metatable)
    views[result] = { buffer = buffer, shape = shape, strides = strides, offset = offset, count = count }
    return result
end

function tensor.state(value)
    return views[value]
end

function tensor.alias(source, shape, strides, offset, count)
    return view(source.buffer, shape, strides, offset, count)
end

function tensor.empty(shape, device_name, dtype_name, output_strides)
    local strides, count = layout.contiguous(shape)
    return view(storage.new(count, dtype.resolve(dtype_name), device_name), shape, output_strides or strides, 0, count)
end

function tensor.symbolic(shape, device_name, dtype_name, strides, count, offset)
    if not strides then strides, count = layout.contiguous(shape) end
    return view({ device = device_name, dtype = dtype_name, symbolic = true }, shape, strides, offset or 0, count)
end

local function filled(shape, device_name, format, value)
    local encoded = format.encode(value)
    local result = tensor.empty(shape, device_name, format.name)
    local state = views[result]
    storage.fill(state.buffer, state.count, format, encoded)
    return result
end

function tensor.full_like(value, fill, dtype_name)
    local source = views[value]
    return filled(source.shape, source.buffer.device, dtype.resolve(dtype_name or source.buffer.dtype), fill)
end

function tensor.bind(name, fn, metamethod)
    methods[name] = fn
    if metamethod == "__unm" then
        local unary = fn
        fn = function(value) return unary(value) end
    end
    if metamethod then metatable[metamethod], symbolic_metatable[metamethod] = fn, fn end
end

function tensor.assert_writable(state)
    assert(not state.buffer.readonly, "cannot write to read-only tensor storage")
    for axis, extent in ipairs(state.shape) do
        assert(state.count == 0 or extent <= 1 or state.strides[axis] ~= 0,
            "cannot write to an overlapping tensor view")
    end
end

function tensor.bump(state)
    storage.bump(state.buffer)
end

local function extra_value(name)
    if name == "int64" then return function(value) return ffi.istype("int64_t", value) end end
    if name == "bool" then return function(value) return type(value) == "boolean" end end
end

local function accepts_scalar(name, value)
    if type(value) == "number" then return true end
    local accepts = extra_value(name)
    return accepts and accepts(value)
end

local function creation_options(options, default_dtype)
    if options == nil then options = {} end
    assert(type(options) == "table", "tensor options must be a table")
    for key in next, options do
        assert(key == "dtype" or key == "device", "unknown tensor option: " .. tostring(key))
    end
    local name = options.dtype
    if name == nil then name = default_dtype end
    return dtype.resolve(name), device.normalize(options.device)
end

local function allow_construction()
    local _, transform = capture.current()
    if transform ~= "ONNX export" then capture.require_eager("tensor construction") end
end

local function new(values, shape, options)
    allow_construction()
    local dtype_name = type(options) == "table" and options.dtype
    local length = layout.dense_length(values, "values", extra_value(dtype_name))
    if shape == nil then
        shape = { length }
    else
        layout.dense_length(shape, "shape")
        shape = layout.copy(shape)
    end
    local strides, count = layout.contiguous(shape)
    assert(length == count, "value count does not match shape")

    local format, device_name = creation_options(options)
    local buffer = storage.new(count, format, device_name)
    storage.populate(buffer, count, values)
    return view(buffer, shape, strides, 0, count)
end

function tensor.new(values, shape, options)
    return new(values, shape, options)
end

function tensor.full(shape, value, options)
    allow_construction()
    layout.dense_length(shape, "shape")
    local format, device_name = creation_options(options)
    assert(accepts_scalar(format.name, value), "fill value must be a number or a scalar matching the dtype")
    return filled(layout.copy(shape), device_name, format, value)
end

function tensor.arange(first, stop, step, options)
    allow_construction()
    if type(stop) == "table" and step == nil and options == nil then
        options, stop = stop, nil
    elseif type(step) == "table" and options == nil then
        options, step = step, nil
    end
    if stop == nil then first, stop = 0, first end
    if step == nil then step = 1 end
    local format, device_name = creation_options(options, "int64")
    assert(format.name ~= "bool", "arange does not support boolean tensors")
    local count, value_at, minimum, maximum = range.plan(first, stop, step, format)
    local output = tensor.empty({ count }, device_name, format.name)
    storage.sequence(views[output].buffer, count, format, value_at, minimum, maximum)
    return output
end

function tensor.new_indices(values, shape, options)
    assert(options == nil or type(options) == "table", "index tensor options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "dtype" or key == "device", "unknown index tensor option: " .. tostring(key))
    end
    local name = options.dtype == nil and "int64" or options.dtype
    assert(dtype.is_integer(name), "index tensors require int32 or int64")
    return new(values, shape, { dtype = name, device = options.device })
end

local function position(state, ...)
    assert(select("#", ...) == #state.shape, "expected one index per dimension")
    local offset = state.offset
    for dimension = 1, #state.shape do
        local index = select(dimension, ...)
        if type(index) == "number" and index < 0 and math.abs(index) < 2^53 and index % 1 == 0 then
            index = state.shape[dimension] + index + 1
        end
        index = layout.index(index, state.shape[dimension], "index")
        offset = offset + (index - 1) * state.strides[dimension]
    end
    return offset
end

function methods:get(...)
    local check = replay.current()
    if check then check(self) end
    capture.require_eager("reading tensor values")
    local state = views[self]
    assert(not state.buffer.symbolic, "cannot read a symbolic tensor")
    return storage.get(state.buffer, position(state, ...))
end

function tensor.set(self, value, ...)
    capture.require_eager("in-place tensor writes")
    local state = views[self]
    assert(accepts_scalar(state.buffer.dtype, value), "value must be a number or a scalar matching the dtype")
    assert(not state.buffer.symbolic, "cannot write a symbolic tensor")
    tensor.assert_writable(state)
    storage.set(state.buffer, position(state, ...), value)
    tensor.bump(state)
    return self
end

methods.set_ = tensor.set

function methods:shape()
    return layout.copy(views[self].shape)
end

function methods:strides()
    return layout.copy(views[self].strides)
end

function methods:numel()
    return views[self].count
end

function methods:dtype()
    return views[self].buffer.dtype
end

function methods:device()
    return views[self].buffer.device
end

function methods:version()
    capture.require_eager("reading tensor versions")
    return storage.version(views[self].buffer)
end

return tensor
