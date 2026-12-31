-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local device = require("snowmoon.core.device")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local tensor = require("snowmoon.core.tensor")
local json = require("snowmoon.checkpoint.header_json")
local payload = require("snowmoon.checkpoint.tensor_bytes")
local mapped_file = require("snowmoon.core.mapped_file")

local safetensors = {}
local formats = { F32 = "float32", F64 = "float64", F16 = "float16", BF16 = "bfloat16", I32 = "int32", I64 = "int64", BOOL = "bool" }
local tags = {}
for tag, name in pairs(formats) do tags[name] = tag end
local extended = {
    U8 = { dtype = "int32", bytes = 1, reader = payload.read_uint8_as_int32 },
    I8 = { dtype = "int32", bytes = 1, reader = payload.read_int8_as_int32 },
    I16 = { dtype = "int32", bytes = 2, reader = payload.read_int16_as_int32 },
    U16 = { dtype = "int32", bytes = 2, reader = payload.read_uint16_as_int32 },
    U32 = { dtype = "int64", bytes = 4, reader = payload.read_uint32_as_int64 },
    F8_E4M3 = { dtype = "float32", bytes = 1, reader = payload.read_float8_e4m3_as_float32 },
    F8_E5M2 = { dtype = "float32", bytes = 1, reader = payload.read_float8_e5m2_as_float32 },
}
local max_header = 100000000

local function plain_metadata(values)
    assert(type(values) == "table", "expected Safetensors string metadata")
    for key, value in pairs(values) do
        assert(type(key) == "string" and type(value) == "string", "expected Safetensors string metadata")
    end
    return values
end

local function parse_header(header, data_size, widen_half)
    local metadata_check = json.decode(header)
    local metadata = metadata_check.__metadata__
    if metadata then
        assert(getmetatable(metadata) == json.object, "expected Safetensors string metadata")
        plain_metadata(metadata)
        setmetatable(metadata, nil)
        metadata_check.__metadata__ = nil
    end

    local entries = {}
    for name, info in pairs(metadata_check) do
        assert(getmetatable(info) == json.object and type(info.dtype) == "string"
            and getmetatable(info.shape) == json.array and getmetatable(info.data_offsets) == json.array,
            "invalid Safetensors tensor descriptor: " .. name)
        local half = info.dtype == "F16" and widen_half
        local extension = extended[info.dtype]
        local format = half and "float32" or (extension and extension.dtype or formats[info.dtype])
        assert(format, "unsupported Safetensors dtype " .. info.dtype .. " for " .. name)
        for _, extent in ipairs(info.shape) do
            assert(type(extent) == "number", "invalid Safetensors tensor shape: " .. name)
        end
        local offsets = info.data_offsets
        local start, finish = offsets[1], offsets[2]
        assert(#offsets == 2 and type(start) == "number" and type(finish) == "number"
            and start >= 0 and start % 1 == 0 and finish % 1 == 0
            and start <= finish and finish <= data_size, "invalid Safetensors offsets: " .. name)
        local _, count = layout.contiguous(info.shape)
        local element_size = half and 2 or (extension and extension.bytes or dtype.resolve(format).bytes)
        assert((finish - start) % element_size == 0 and (finish - start) / element_size == count,
            "Safetensors tensor byte count does not match shape: " .. name)
        entries[#entries + 1] = { name = name, dtype = format, shape = info.shape, half = half,
            tag = info.dtype, reader = extension and extension.reader or nil, start = start, finish = finish }
    end
    table.sort(entries, function(a, b)
        if a.start == b.start then return a.finish < b.finish end
        return a.start < b.start
    end)
    local position = 0
    for _, entry in ipairs(entries) do
        assert(entry.start == position, "gap or overlap in Safetensors offsets: " .. entry.name)
        position = entry.finish
    end
    assert(position == data_size, "unindexed data in Safetensors file")
    return entries, metadata or {}
end

local function fields(file, widen_half)
    assert(ffi.abi("le"), "Safetensors requires a little-endian host")
    local length = assert(file:seek("end"))
    assert(length < 2^53, "Safetensors file exceeds exact integer range")
    assert(file:seek("set", 0))
    local function bytes(count)
        local data = file:read(count)
        assert(data and #data == count, "truncated Safetensors file")
        return data
    end
    local word = ffi.new("uint64_t[1]")
    ffi.copy(word, bytes(8), 8)
    assert(word[0] <= max_header, "Safetensors header exceeds size limit")
    local header_size = tonumber(word[0])
    local data_size = length - 8 - header_size
    assert(header_size > 0 and data_size >= 0, "invalid Safetensors header length")
    local entries, metadata = parse_header(bytes(header_size), data_size, widen_half)
    return entries, metadata, bytes, 8 + header_size
end

local function mmap_fields(path, widen_half)
    assert(ffi.abi("le"), "Safetensors requires a little-endian host")
    local mapping = mapped_file.open(path)
    local length = mapping:size()
    if length < 8 then
        mapping:close()
        error("truncated Safetensors file")
    end
    local head = mapping:read_string(0, 8)
    local word = ffi.new("uint64_t[1]")
    ffi.copy(word, head, 8)
    if word[0] > max_header then
        mapping:close()
        error("Safetensors header exceeds size limit")
    end
    local header_size = tonumber(word[0])
    local data_size = length - 8 - header_size
    if not (header_size > 0 and data_size >= 0) then
        mapping:close()
        error("invalid Safetensors header length")
    end
    local ok, entries, metadata = pcall(function()
        return parse_header(mapping:read_string(8, header_size), data_size, widen_half)
    end)
    if not ok then
        mapping:close()
        error(entries)
    end
    return mapping, entries, metadata, 8 + header_size
end
local function read_entry(bytes, entry, format)
    local length = entry.finish - entry.start
    if entry.reader then return entry.reader(bytes, entry.shape, length) end
    if entry.half then return payload.read_half_as_float(bytes, entry.shape, length) end
    if entry.dtype == "bfloat16" and format == "float32" then
        return payload.read_bfloat16_as_float(bytes, entry.shape, length)
    end
    return payload.read(bytes, entry.shape, entry.dtype, length)
end

function safetensors.read(file, widen_half)
    local entries, metadata, bytes = fields(file, widen_half)
    local tensors = {}
    for _, entry in ipairs(entries) do
        tensors[entry.name] = read_entry(bytes, entry, entry.dtype)
    end
    return { tensors = tensors, metadata = metadata }
end

local mapped_tensor

function safetensors.mmap(path, widen_half)
    local mapping, entries, metadata, start = mmap_fields(path, widen_half)
    local tensors = {}
    local ok, problem = pcall(function()
        for _, entry in ipairs(entries) do
            tensors[entry.name] = mapped_tensor(mapping, start, entry, "cpu", entry.dtype)
        end
    end)
    mapping:close()
    if not ok then error(problem) end
    return { tensors = tensors, metadata = metadata }
end

local function tensor_request(indexed, name, options)
    assert(type(name) == "string", "expected a Safetensors tensor name")
    local entry = assert(indexed[name], "missing Safetensors tensor " .. name)
    assert(options == nil or type(options) == "table", "expected Safetensors tensor options")
    options = options or {}
    for key in pairs(options) do
        assert(key == "shape" or key == "source_dtype" or key == "dtype" or key == "device",
            "unknown Safetensors tensor option: " .. tostring(key))
    end
    if options.shape ~= nil then
        layout.dense_length(options.shape, "Safetensors shape")
        assert(layout.same_shape(options.shape, entry.shape), "Safetensors shape mismatch for " .. name)
    end
    local source_dtype = entry.half and "float16" or entry.dtype
    assert(options.source_dtype == nil or options.source_dtype == source_dtype
        or options.source_dtype == entry.tag,
        "Safetensors source dtype mismatch for " .. name)
    local target = device.normalize(options.device)
    local format = dtype.resolve(options.dtype == nil and entry.dtype or options.dtype).name
    assert(format == entry.dtype or (dtype.is_floating(format) and dtype.is_floating(entry.dtype)),
        "Safetensors dtype conversion requires floating-point tensors: " .. name)
    return entry, target, format
end

function safetensors.reader(file, widen_half)
    local entries, metadata, bytes, start = fields(file, widen_half)
    local indexed, names = {}, {}
    for index, entry in ipairs(entries) do
        indexed[entry.name], names[index] = entry, entry.name
    end
    table.sort(names)
    local function read(name, options)
        assert(io.type(file) == "file", "Safetensors reader is closed")
        local entry, target, format = tensor_request(indexed, name, options)
        assert(file:seek("set", start + entry.start))
        local value = read_entry(bytes, entry, format)
        if value:dtype() ~= format then value = value:cast(format) end
        if target ~= "cpu" then value = value:to(target) end
        return value
    end
    local function inspect(name, options)
        local entry, target, format = tensor_request(indexed, name, options)
        local shape = {}
        for axis, extent in ipairs(entry.shape) do shape[axis] = extent end
        return { shape = shape, dtype = format, device = target }
    end
    return read, names, metadata, inspect
end

mapped_tensor = function(mapping, start, entry, target, format)
    local native = entry.reader == nil and not entry.half and formats[entry.tag] == entry.dtype
    if (target == "cpu" or target == "cuda") and format == entry.dtype and native then
        if (entry.finish - entry.start) == 0 then
            return tensor.empty(entry.shape, target, entry.dtype)
        end
        if ((start + entry.start) % dtype.resolve(entry.dtype).bytes) == 0 then
            local item = dtype.resolve(entry.dtype)
            local _, count = layout.contiguous(entry.shape)
            local buffer = {
                data = ffi.cast(item.pointer, mapping:address(start + entry.start,
                    entry.finish - entry.start)),
                device = "cpu", dtype = entry.dtype, version = 0, readonly = true,
                owner = mapping:retain(),
            }
            local mapped = tensor.alias({ buffer = buffer }, entry.shape,
                layout.contiguous(entry.shape), 0, count)
            return target == "cpu" and mapped or mapped:to(target)
        end
    end
    local position = start + entry.start
    local function bytes(count)
        local value = mapping:read_string(position, count)
        position = position + count
        return value
    end
    local value = read_entry(bytes, entry, format)
    if value:dtype() ~= format then value = value:cast(format) end
    if target ~= "cpu" then value = value:to(target) end
    return value
end

function safetensors.mmap_reader(path, widen_half)
    local mapping, entries, metadata, start = mmap_fields(path, widen_half)
    local indexed, names = {}, {}
    for index, entry in ipairs(entries) do
        indexed[entry.name], names[index] = entry, entry.name
    end
    table.sort(names)
    local closed = false
    local function close()
        if closed then return end
        closed = true
        mapping:close()
    end
    local function read(name, options)
        assert(not closed, "Safetensors reader is closed")
        local entry, target, format = tensor_request(indexed, name, options)
        return mapped_tensor(mapping, start, entry, target, format)
    end
    return read, names, metadata, close
end

local function sorted_keys(map)
    local keys = {}
    for key in pairs(map) do
        assert(type(key) == "string", "expected string Safetensors names")
        keys[#keys + 1] = key
    end
    table.sort(keys)
    return keys
end

function safetensors.write(file, tensors, metadata)
    assert(ffi.abi("le"), "Safetensors requires a little-endian host")
    assert(type(tensors) == "table" and not getmetatable(tensors), "expected a plain named tensor table")
    local names, entries, finish = sorted_keys(tensors), {}, 0
    if metadata then
        plain_metadata(metadata)
        local pairs_json = {}
        for _, key in ipairs(sorted_keys(metadata)) do
            pairs_json[#pairs_json + 1] = json.quote(key) .. ":" .. json.quote(metadata[key])
        end
        entries[#entries + 1] = '"__metadata__":{' .. table.concat(pairs_json, ",") .. "}"
    end
    for _, name in ipairs(names) do
        assert(name ~= "__metadata__", "reserved Safetensors tensor name: " .. name)
        local state = assert(tensor.state(tensors[name]), "expected tensor for " .. name)
        local format = assert(tags[state.buffer.dtype], "unsupported Safetensors dtype for " .. name)
        local start = finish
        finish = start + state.count * dtype.resolve(state.buffer.dtype).bytes
        assert(finish < 2^53, "Safetensors payload exceeds exact integer range")
        local shape = {}
        for axis, extent in ipairs(state.shape) do shape[axis] = ("%.0f"):format(extent) end
        entries[#entries + 1] = ('%s:{"dtype":"%s","shape":[%s],"data_offsets":[%.0f,%.0f]}')
            :format(json.quote(name), format, table.concat(shape, ","), start, finish)
    end
    local header = "{" .. table.concat(entries, ",") .. "}"
    local padding = (8 - #header % 8) % 8
    assert(#header + padding <= max_header and #header + padding + 8 + finish < 2^53,
        "Safetensors output exceeds header or file size limit")
    local word = ffi.new("uint64_t[1]", #header + padding)
    assert(file:write(ffi.string(word, 8), header, string.rep(" ", padding)))
    for _, name in ipairs(names) do payload.write(file, tensors[name]) end
end

return safetensors
