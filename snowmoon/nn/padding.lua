-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local joining = require("snowmoon.ops.primitives.concat")
local movement = require("snowmoon.ops.composites.movement")
local pad = require("snowmoon.ops.primitives.pad")
local tensor = require("snowmoon.core.tensor")

local padding = {}

local function parse_padding(value, name)
    local entries
    if type(value) == "number" then
        entries = { value, value, value, value }
    else
        assert(type(value) == "table", name .. " padding must be an integer or four-element array")
        entries = {}
        for key, entry in pairs(value) do
            assert(type(key) == "number" and key >= 1 and key <= 4 and key % 1 == 0,
                name .. " padding must be a dense four-element array")
            entries[key] = entry
        end
        for index = 1, 4 do
            assert(entries[index] ~= nil, name .. " padding must contain four entries")
        end
    end
    for _, entry in ipairs(entries) do
        assert(type(entry) == "number" and entry >= 0 and entry < 2^53 and entry % 1 == 0,
            name .. " padding entries must be non-negative exact integers")
    end
    return entries[1], entries[2], entries[3], entries[4]
end

local function make(name, fixed_value)
    return function(padding_value, value)
        local left, right, top, bottom = parse_padding(padding_value, name)
        local fill = fixed_value and 0 or value
        if fill == nil then fill = 0 end
        assert(type(fill) == "number" and fill == fill and math.abs(fill) < math.huge,
            name .. " value must be a finite number")
        local layer = Module(function(_, input)
            local current = assert(tensor.state(input), name .. " expects a tensor")
            assert(#current.shape >= 3, name .. " expects {..., height, width, channels} input")
            local format = current.buffer.dtype
            assert(format == "float32" or format == "float64" or format == "bfloat16",
                name .. " supports float32, float64, and bfloat16 tensors")
            local widths = {}
            for axis = 1, #current.shape do widths[axis] = { 0, 0 } end
            widths[#current.shape - 2] = { top, bottom }
            widths[#current.shape - 1] = { left, right }
            return pad(input, widths, { value = fill })
        end)
        layer.padding = { left, right, top, bottom }
        layer.value = fill
        return layer
    end
end

local function parse_padding1d(value, name)
    local entries
    if type(value) == "number" then
        entries = { value, value }
    else
        assert(type(value) == "table", name .. " padding must be an integer or two-element array")
        entries = {}
        for key, entry in pairs(value) do
            assert(type(key) == "number" and key >= 1 and key <= 2 and key % 1 == 0,
                name .. " padding must be a dense two-element array")
            entries[key] = entry
        end
        assert(entries[1] ~= nil and entries[2] ~= nil, name .. " padding must contain two entries")
    end
    for _, entry in ipairs(entries) do
        assert(type(entry) == "number" and entry >= 0 and entry < 2^53 and entry % 1 == 0,
            name .. " padding entries must be non-negative exact integers")
    end
    return entries[1], entries[2]
end

local function make1d(name, fixed_value)
    return function(padding_value, value)
        local left, right = parse_padding1d(padding_value, name)
        local fill = fixed_value and 0 or value
        if fill == nil then fill = 0 end
        assert(type(fill) == "number" and fill == fill and math.abs(fill) < math.huge,
            name .. " value must be a finite number")
        local layer = Module(function(_, input)
            local current = assert(tensor.state(input), name .. " expects a tensor")
            assert(#current.shape >= 2, name .. " expects {..., time, channels} input")
            local format = current.buffer.dtype
            assert(format == "float32" or format == "float64" or format == "bfloat16",
                name .. " supports float32, float64, and bfloat16 tensors")
            local widths = {}
            for axis = 1, #current.shape do widths[axis] = { 0, 0 } end
            widths[#current.shape - 1] = { left, right }
            return pad(input, widths, { value = fill })
        end)
        layer.padding = { left, right }
        layer.value = fill
        return layer
    end
end

local function parse_padding3d(value, name)
    local entries
    if type(value) == "number" then
        entries = { value, value, value, value, value, value }
    else
        assert(type(value) == "table", name .. " padding must be an integer or six-element array")
        entries = {}
        for key, entry in pairs(value) do
            assert(type(key) == "number" and key >= 1 and key <= 6 and key % 1 == 0,
                name .. " padding must be a dense six-element array")
            entries[key] = entry
        end
        for index = 1, 6 do
            assert(entries[index] ~= nil, name .. " padding must contain six entries")
        end
    end
    for _, entry in ipairs(entries) do
        assert(type(entry) == "number" and entry >= 0 and entry < 2^53 and entry % 1 == 0,
            name .. " padding entries must be non-negative exact integers")
    end
    return entries
end

local function make3d(name, fixed_value)
    return function(padding_value, value)
        local entries = parse_padding3d(padding_value, name)
        local left, right, top, bottom, front, back = unpack(entries)
        local fill = fixed_value and 0 or value
        if fill == nil then fill = 0 end
        assert(type(fill) == "number" and fill == fill and math.abs(fill) < math.huge,
            name .. " value must be a finite number")
        local layer = Module(function(_, input)
            local current = assert(tensor.state(input), name .. " expects a tensor")
            assert(#current.shape >= 4, name .. " expects {..., depth, height, width, channels} input")
            local format = current.buffer.dtype
            assert(format == "float32" or format == "float64" or format == "bfloat16",
                name .. " supports float32, float64, and bfloat16 tensors")
            local widths = {}
            for axis = 1, #current.shape do widths[axis] = { 0, 0 } end
            local rank = #current.shape
            widths[rank - 3] = { front, back }
            widths[rank - 2] = { top, bottom }
            widths[rank - 1] = { left, right }
            return pad(input, widths, { value = fill })
        end)
        layer.padding = { left, right, top, bottom, front, back }
        layer.value = fill
        return layer
    end
end

local function join_axis(parts, axis)
    if #parts == 1 then return parts[1] end
    return joining.concat(parts, axis)
end

local function periodic_pad_axis(input, axis, extent, before, after, device, name)
    if before == 0 and after == 0 then return input end
    assert(extent > 0, name .. " requires a non-empty input extent for circular padding")
    local parts = {}
    if before > 0 then
        local cycles, remainder = math.floor(before / extent), before % extent
        if remainder > 0 then parts[#parts + 1] = input:slice(axis, extent - remainder + 1, extent) end
        for _ = 1, cycles do parts[#parts + 1] = input end
    end
    parts[#parts + 1] = input
    if after > 0 then
        local cycles, remainder = math.floor(after / extent), after % extent
        for _ = 1, cycles do parts[#parts + 1] = input end
        if remainder > 0 then parts[#parts + 1] = input:slice(axis, 1, remainder) end
    end
    return join_axis(parts, axis)
end

local function circular_padding(name, rank)
    return function(padding_value)
        local parse = rank == 1 and parse_padding1d or (rank == 2 and parse_padding or parse_padding3d)
        local layer
        if rank == 2 then
            local left, right, top, bottom = parse(padding_value, name)
            layer = Module(function(_, input)
                local current = assert(tensor.state(input), name .. " expects a tensor")
                assert(#current.shape >= 3, name .. " expects {..., height, width, channels} input")
                local format = current.buffer.dtype
                assert(format == "float32" or format == "float64" or format == "bfloat16",
                    name .. " supports float32, float64, and bfloat16 tensors")
                local current_rank = #current.shape
                local output = periodic_pad_axis(input, current_rank - 2, current.shape[current_rank - 2],
                    top, bottom, current.buffer.device, name)
                return periodic_pad_axis(output, current_rank - 1, current.shape[current_rank - 1],
                    left, right, current.buffer.device, name)
            end)
            layer.padding = { left, right, top, bottom }
        elseif rank == 1 then
            local left, right = parse(padding_value, name)
            layer = Module(function(_, input)
                local current = assert(tensor.state(input), name .. " expects a tensor")
                assert(#current.shape >= 2, name .. " expects {..., time, channels} input")
                local format = current.buffer.dtype
                assert(format == "float32" or format == "float64" or format == "bfloat16",
                    name .. " supports float32, float64, and bfloat16 tensors")
                local current_rank = #current.shape
                return periodic_pad_axis(input, current_rank - 1, current.shape[current_rank - 1],
                    left, right, current.buffer.device, name)
            end)
            layer.padding = { left, right }
        else
            local entries = parse(padding_value, name)
            local left, right, top, bottom, front, back = unpack(entries)
            layer = Module(function(_, input)
                local current = assert(tensor.state(input), name .. " expects a tensor")
                assert(#current.shape >= 4, name .. " expects {..., depth, height, width, channels} input")
                local format = current.buffer.dtype
                assert(format == "float32" or format == "float64" or format == "bfloat16",
                    name .. " supports float32, float64, and bfloat16 tensors")
                local current_rank = #current.shape
                local output = periodic_pad_axis(input, current_rank - 3, current.shape[current_rank - 3],
                    front, back, current.buffer.device, name)
                output = periodic_pad_axis(output, current_rank - 2, current.shape[current_rank - 2],
                    top, bottom, current.buffer.device, name)
                return periodic_pad_axis(output, current_rank - 1, current.shape[current_rank - 1],
                    left, right, current.buffer.device, name)
            end)
            layer.padding = { left, right, top, bottom, front, back }
        end
        return layer
    end
end

padding.CircularPad1d = circular_padding("CircularPad1d", 1)
padding.CircularPad2d = circular_padding("CircularPad2d", 2)
padding.CircularPad3d = circular_padding("CircularPad3d", 3)
padding.ZeroPad2d = make("ZeroPad2d", true)
padding.ConstantPad2d = make("ConstantPad2d", false)
padding.ZeroPad1d = make1d("ZeroPad1d", true)
padding.ConstantPad1d = make1d("ConstantPad1d", false)

local function pad_axis(input, axis, extent, before, after, reflect, device, name, label)
    if before == 0 and after == 0 then return input end
    assert(extent > 0, name .. " requires a non-empty input extent for padding")
    if reflect then
        local prefix = label and (label .. " ") or ""
        assert(before < extent and after < extent,
            name .. " " .. prefix .. "padding must be smaller than input extent")
    end
    local parts = {}
    if reflect then
        if before > 0 then
            parts[#parts + 1] = movement.flip(input:slice(axis, 2, before + 1), axis)
        end
        parts[#parts + 1] = input
        if after > 0 then
            parts[#parts + 1] = movement.flip(input:slice(axis, extent - after, extent - 1), axis)
        end
    else
        if before > 0 then
            local edge = input:slice(axis, 1, 1)
            for _ = 1, before do parts[#parts + 1] = edge end
        end
        parts[#parts + 1] = input
        if after > 0 then
            local edge = input:slice(axis, extent, extent)
            for _ = 1, after do parts[#parts + 1] = edge end
        end
    end
    return join_axis(parts, axis)
end

local function geometric_padding(name, reflect)
    return function(padding_value)
        local left, right, top, bottom = parse_padding(padding_value, name)
        local layer = Module(function(_, input)
            local current = assert(tensor.state(input), name .. " expects a tensor")
            assert(#current.shape >= 3, name .. " expects {..., height, width, channels} input")
            local format = current.buffer.dtype
            assert(format == "float32" or format == "float64" or format == "bfloat16",
                name .. " supports float32, float64, and bfloat16 tensors")
            local rank = #current.shape
            local height, width = current.shape[rank - 2], current.shape[rank - 1]
            local output = input
            output = pad_axis(output, rank - 2, height, top, bottom, reflect, current.buffer.device, name, "vertical")
            output = pad_axis(output, rank - 1, width, left, right, reflect, current.buffer.device, name, "horizontal")
            return output
        end)
        layer.padding = { left, right, top, bottom }
        return layer
    end
end

local function geometric_padding1d(name, reflect)
    return function(padding_value)
        local left, right = parse_padding1d(padding_value, name)
        local layer = Module(function(_, input)
            local current = assert(tensor.state(input), name .. " expects a tensor")
            assert(#current.shape >= 2, name .. " expects {..., time, channels} input")
            local format = current.buffer.dtype
            assert(format == "float32" or format == "float64" or format == "bfloat16",
                name .. " supports float32, float64, and bfloat16 tensors")
            local rank = #current.shape
            local time = current.shape[rank - 1]
            return pad_axis(input, rank - 1, time, left, right, reflect, current.buffer.device, name, "time")
        end)
        layer.padding = { left, right }
        return layer
    end
end

local function geometric_padding3d(name, reflect)
    return function(padding_value)
        local entries = parse_padding3d(padding_value, name)
        local left, right, top, bottom, front, back = unpack(entries)
        local layer = Module(function(_, input)
            local current = assert(tensor.state(input), name .. " expects a tensor")
            assert(#current.shape >= 4, name .. " expects {..., depth, height, width, channels} input")
            local format = current.buffer.dtype
            assert(format == "float32" or format == "float64" or format == "bfloat16",
                name .. " supports float32, float64, and bfloat16 tensors")
            local rank = #current.shape
            local depth, height, width = current.shape[rank - 3], current.shape[rank - 2], current.shape[rank - 1]
            local output = input
            output = pad_axis(output, rank - 3, depth, front, back, reflect, current.buffer.device, name, "depth")
            output = pad_axis(output, rank - 2, height, top, bottom, reflect, current.buffer.device, name, "vertical")
            output = pad_axis(output, rank - 1, width, left, right, reflect, current.buffer.device, name, "horizontal")
            return output
        end)
        layer.padding = { left, right, top, bottom, front, back }
        return layer
    end
end

padding.ReflectionPad2d = geometric_padding("ReflectionPad2d", true)
padding.ReplicationPad2d = geometric_padding("ReplicationPad2d", false)
padding.ReflectionPad1d = geometric_padding1d("ReflectionPad1d", true)
padding.ReplicationPad1d = geometric_padding1d("ReplicationPad1d", false)
padding.ReflectionPad3d = geometric_padding3d("ReflectionPad3d", true)
padding.ReplicationPad3d = geometric_padding3d("ReplicationPad3d", false)

padding.ZeroPad3d = make3d("ZeroPad3d", true)
padding.ConstantPad3d = make3d("ConstantPad3d", false)

return padding
