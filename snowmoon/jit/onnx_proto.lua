-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local dtype = require("snowmoon.core.dtype")
local payload = require("snowmoon.core.tensor_bytes")
local tensor = require("snowmoon.core.tensor")

local proto = {}
proto.types = { float32 = 1, int32 = 6, int64 = 7, bool = 9, float16 = 10, float64 = 11, bfloat16 = 16 }

local function varint(value)
    local bytes = {}
    while value >= 128 do
        bytes[#bytes + 1] = string.char(value % 128 + 128)
        value = math.floor(value / 128)
    end
    bytes[#bytes + 1] = string.char(value)
    return table.concat(bytes)
end

local function int(field, value) return varint(field * 8) .. varint(value) end
local function header(field, length) return varint(field * 8 + 2) .. varint(length) end
local function message(field, value) return header(field, #value) .. value end

local function attributes(items)
    local parts = {}
    for _, item in ipairs(items or {}) do
        local name, value = unpack(item)
        local entry = { message(1, name) }
        if type(value) == "table" then
            entry[#entry + 1] = int(20, 7)
            for _, number in ipairs(value) do entry[#entry + 1] = int(8, number) end
        elseif type(value) == "string" then
            entry[#entry + 1] = int(20, 3)
            entry[#entry + 1] = message(4, value)
        else
            entry[#entry + 1] = int(20, 2)
            entry[#entry + 1] = int(3, value)
        end
        parts[#parts + 1] = message(5, table.concat(entry))
    end
    return table.concat(parts)
end

local function node(spec)
    local fields = {}
    for _, name in ipairs(spec.inputs) do fields[#fields + 1] = message(1, name) end
    for _, name in ipairs(spec.outputs or { spec.output }) do fields[#fields + 1] = message(2, name) end
    fields[#fields + 1] = message(4, spec.op)
    fields[#fields + 1] = attributes(spec.attributes)
    return table.concat(fields)
end

local function signature(value)
    local dims = {}
    for _, extent in ipairs(value.shape) do dims[#dims + 1] = message(1, int(1, extent)) end
    local type_info = int(1, proto.types[value.dtype]) .. message(2, table.concat(dims))
    return message(1, value.name) .. message(2, message(1, type_info))
end

function proto.prepare(model)
    assert(ffi.abi("le"), "ONNX export requires a little-endian host")
    local parts, size = {}, 0
    local function add(prefix, value, length)
        parts[#parts + 1] = { prefix, value }
        size = size + #prefix + (length or 0)
    end
    for _, spec in ipairs(model.nodes) do add(message(1, node(spec))) end
    add(message(2, "snowmoon"))
    for _, initializer in ipairs(model.initializers) do
        local value = initializer.value
        local state = tensor.state(value)
        local format = state.buffer.dtype
        local length = state.count * dtype.resolve(format).bytes
        local fields = {}
        for _, extent in ipairs(state.shape) do fields[#fields + 1] = int(1, extent) end
        fields[#fields + 1] = int(2, proto.types[format])
        fields[#fields + 1] = message(8, initializer.name)
        fields[#fields + 1] = header(9, length)
        local prefix = table.concat(fields)
        add(header(5, #prefix + length) .. prefix, value, length)
    end
    for _, input in ipairs(model.inputs) do add(message(11, signature(input))) end
    for _, output in ipairs(model.outputs) do add(message(12, signature(output))) end

    local prefix = int(1, 8) .. message(2, "Snowmoon") .. message(8, int(2, 18)) .. header(7, size)
    assert(#prefix + size < 2^31, "ONNX model exceeds the 2 GiB inline data limit")
    return function(file)
        assert(file:write(prefix))
        for _, part in ipairs(parts) do
            assert(file:write(part[1]))
            if part[2] then payload.write(file, part[2]) end
        end
    end
end

return proto
