local ffi = require("ffi")
local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")
local device = require("snowmoon.core.device")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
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

function tensor.empty(shape, device_name, dtype_name)
    local strides, count = layout.contiguous(shape)
    return view(storage.new(count, dtype.resolve(dtype_name), device_name), shape, strides, 0, count)
end

function tensor.symbolic(shape, device_name, dtype_name, strides, count, offset)
    if not strides then strides, count = layout.contiguous(shape) end
    return view({ device = device_name, dtype = dtype_name, symbolic = true }, shape, strides, offset or 0, count)
end

function tensor.full_like(value, fill, dtype_name)
    local source = views[value]
    local result = tensor.empty(source.shape, source.buffer.device, dtype_name or source.buffer.dtype)
    local state = views[result]
    storage.populate(state.buffer, state.count, nil, fill)
    return result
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
    for axis, extent in ipairs(state.shape) do
        assert(state.count == 0 or extent <= 1 or state.strides[axis] ~= 0,
            "cannot write to an overlapping tensor view")
    end
end

function tensor.bump(state)
    state.buffer.version = state.buffer.version + 1
end

local function accepts_int64(value)
    return ffi.istype("int64_t", value)
end

local function new(values, shape, options, index_limit, zero_padding)
    capture.require_eager("tensor construction")
    local dtype_name = type(options) == "table" and options.dtype
    local length = layout.dense_length(values, "values", dtype_name == "int64" and accepts_int64 or nil)
    if shape == nil then
        shape = { length }
    else
        layout.dense_length(shape, "shape")
        shape = layout.copy(shape)
    end
    local strides, count = layout.contiguous(shape)
    assert(length == count, "value count does not match shape")

    if options == nil then
        options = {}
    end
    assert(type(options) == "table", "tensor options must be a table")
    for key in next, options do
        assert(key == "dtype" or key == "device", "unknown tensor option: " .. tostring(key))
    end
    local buffer = storage.new(count, dtype.resolve(options.dtype), device.normalize(options.device))
    storage.populate(buffer, count, values, nil, index_limit, zero_padding)
    return view(buffer, shape, strides, 0, count)
end

function tensor.new(values, shape, options)
    return new(values, shape, options)
end

function tensor.indices(values, shape, device_name, classes, zero_padding)
    assert(type(classes) == "number" and classes >= 1 and classes <= 2^24 and classes % 1 == 0,
        "expected an exact float32 class limit")
    return new(values, shape, { device = device_name }, classes, zero_padding)
end

function tensor.new_indices(values, shape, options)
    assert(options == nil or type(options) == "table", "index tensor options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "dtype" or key == "device", "unknown index tensor option: " .. tostring(key))
    end
    local name = options.dtype == nil and "int32" or options.dtype
    assert(dtype.is_integer(name), "index tensors require int32 or int64")
    return new(values, shape, { dtype = name, device = options.device })
end

local function position(state, ...)
    assert(select("#", ...) == #state.shape, "expected one index per dimension")
    local offset = state.offset
    for dimension = 1, #state.shape do
        local index = layout.index(select(dimension, ...), state.shape[dimension], "index")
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
    assert(type(value) == "number" or (state.buffer.dtype == "int64" and accepts_int64(value)),
        "value must be a number or an exact int64 for an int64 tensor")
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
    return views[self].buffer.version
end

return tensor
