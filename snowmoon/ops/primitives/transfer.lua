-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.elementwise")
local cuda = require("snowmoon.backend.cuda.transfer")
local metal = require("snowmoon.backend.metal.ops")
local rocm = require("snowmoon.backend.rocm.ops")
local capture = require("snowmoon.core.capture")
local device = require("snowmoon.core.device")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local transfer = {
    cpu = function(output, _, inputs) cpu.pack(output.buffer.data, inputs[1]) end,
    cuda = cuda,
    metal = metal.transfer,
    rocm = rocm.transfer,
}

registry.define{
    name = "to", arity = 1, parameters = 1, bfloat16 = true, float16 = true, float64 = true, integer = true, boolean = true, higher_order = true,
    shape = function(inputs, target)
        assert(target ~= nil, "to requires a device")
        target = device.normalize(target)
        local source = inputs[1].buffer.device
        assert(source == target or source == "cpu" or target == "cpu", "transfer between accelerator devices through CPU")
        return { shape = inputs[1].shape, device = target }
    end,
    forward = transfer,
    jvp = function(d, _, plan) return d[1]:to(plan.device) end,
    backward = function(g, node) return g:to(node.arguments[1]:device()) end,
}

local function copy(output, plan, inputs)
    if output.count == 0 then return end
    local source = inputs[1]
    local device_name = source.buffer.device
    if plan.copy_storage then
        local bytes = source.count * dtype.resolve(source.buffer.dtype).bytes
        memory.copy(output.buffer.data, device_name, source.buffer.data + source.offset, device_name, bytes, source)
    else
        transfer[device_name](output, plan, inputs)
    end
end

registry.define{
    name = "clone", arity = 1, parameters = 1, bfloat16 = true, float16 = true, float64 = true, integer = true, boolean = true, internal = true, higher_order = true,
    shape = function(inputs, preserve)
        local input = inputs[1]
        local strides
        if preserve and layout.is_non_overlapping_and_dense(input) then strides = input.strides end
        return { shape = input.shape, strides = strides, count = input.count,
            copy_storage = strides ~= nil or layout.is_contiguous(input) }
    end,
    forward = { cpu = copy, cuda = copy, metal = function(output, _, inputs) metal.copy(output, inputs[1]) end,
        rocm = function(output, _, inputs) rocm.copy(output, inputs[1]) end },
    jvp = function(d, _, _, _, preserve) return registry.call("clone", d[1], preserve) end,
    backward = function(g) return g end,
}

local function detach(input)
    return tensor.alias(input, input.shape, input.strides, input.offset, input.count)
end

registry.define{
    name = "detach", arity = 1, view = true, bfloat16 = true, float16 = true, float64 = true, integer = true, boolean = true,
    shape = function(inputs) return inputs[1] end,
    forward = { cpu = detach, cuda = detach, metal = detach, rocm = detach },
    jvp = false,
}

local function clone(value, options)
    assert(options == nil or type(options) == "table", "clone options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "memory_format", "unknown clone option: " .. tostring(key))
    end
    local format = options.memory_format
    assert(format == nil or format == "preserve" or format == "contiguous",
        "clone memory_format must be 'preserve' or 'contiguous'")
    return registry.call("clone", value, format ~= "contiguous")
end

local function flat_values(input, decode)
    local values, data = {}, input.buffer.data
    local contiguous = layout.is_contiguous(input)
    for index = 0, input.count - 1 do
        local offset = contiguous and input.offset + index
            or layout.offset(index, input.shape, input.strides, input.offset)
        values[index + 1] = decode(data[offset])
    end
    return values
end

local function nested_values(input, decode)
    local shape, strides, data = input.shape, input.strides, input.buffer.data
    local rank = #shape
    if rank == 0 then return decode(data[input.offset]) end
    local values = {}
    local tables, offsets, indices = { values }, { input.offset }, { 1 }
    local axis = 1
    while axis > 0 do
        local current, offset, index = tables[axis], offsets[axis], indices[axis]
        if axis == rank then
            for position = 1, shape[axis] do
                current[position] = decode(data[offset + (position - 1) * strides[axis]])
            end
            axis = axis - 1
        elseif index <= shape[axis] then
            local child = {}
            current[index] = child
            indices[axis] = index + 1
            tables[axis + 1], offsets[axis + 1], indices[axis + 1] =
                child, offset + (index - 1) * strides[axis], 1
            axis = axis + 1
        else
            axis = axis - 1
        end
    end
    return values
end

local function to_table(value, options)
    capture.require_eager("reading tensor values")
    local input = assert(tensor.state(value), "to_table expects a tensor")
    local check = replay.current()
    if check then check(value) end
    assert(options == nil or type(options) == "table", "to_table options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "flat", "unknown to_table option: " .. tostring(key))
    end
    assert(options.flat == nil or type(options.flat) == "boolean", "to_table flat must be a boolean")

    local format = dtype.resolve(input.buffer.dtype)
    if input.buffer.device ~= "cpu" and input.count > 0 then
        local host = tensor.state(tensor.empty(input.shape, "cpu", format.name))
        transfer[input.buffer.device](host, nil, { input })
        input = host
    end
    if options.flat then return flat_values(input, format.decode) end
    return nested_values(input, format.decode)
end

local function contiguous(value)
    local input = assert(tensor.state(value), "contiguous expects a tensor")
    if layout.is_contiguous(input) then return value end
    return registry.call("clone", value, false)
end

tensor.bind("clone", clone)
tensor.bind("to_table", to_table)
tensor.bind("contiguous", contiguous)
return { clone = clone, to_table = to_table, contiguous = contiguous }
