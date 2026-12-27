-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local bit = require("bit")
local capture = require("snowmoon.core.capture")
local checkpoint_file = require("snowmoon.core.checkpoint_file")
local mapped_file = require("snowmoon.core.mapped_file")
local device_api = require("snowmoon.core.device")
local dtype_api = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")
local payload = require("snowmoon.core.tensor_bytes")
local gzip = require("snowmoon.data.gzip")
local archive = require("snowmoon.data.npz_archive")
local json = require("snowmoon.core.json")

local npy = {}
local max_header = 10000000

local formats = {
    f2 = { dtype = "float32", bytes = 2, half = true },
    f4 = { dtype = "float32", bytes = 4 },
    f8 = { dtype = "float64", bytes = 8 },
    i1 = { dtype = "int32", bytes = 1, reader = payload.read_int8_as_int32 },
    i2 = { dtype = "int32", bytes = 2, reader = payload.read_int16_as_int32 },
    i4 = { dtype = "int32", bytes = 4 },
    i8 = { dtype = "int64", bytes = 8 },
    u1 = { dtype = "int32", bytes = 1, reader = payload.read_uint8_as_int32 },
    u2 = { dtype = "int32", bytes = 2, reader = payload.read_uint16_as_int32 },
    u4 = { dtype = "int64", bytes = 4, reader = payload.read_uint32_as_int64 },
    b1 = { dtype = "bool", bytes = 1 },
}
local write_tags = {
    float32 = "<f4", float64 = "<f8", float16 = "<f2", int32 = "<i4", int64 = "<i8", bool = "|b1",
}

local function parse_shape(text)
    local shape, next_dim = {}, text:match("^%s*()")
    while next_dim <= #text do
        local digits, after = text:match("^(%d+)%s*()", next_dim)
        assert(digits, "invalid NPY shape: " .. text)
        local extent = tonumber(digits)
        assert(extent < 2^53, "NPY shape exceeds exact integer range")
        shape[#shape + 1] = extent
        if after > #text then
            assert(#shape > 1, "invalid NPY shape: " .. text)
            break
        end
        assert(text:sub(after, after) == ",", "invalid NPY shape: " .. text)
        next_dim = text:match("^%s*()", after + 1)
    end
    return shape
end

local function parse_header(text)
    assert(type(text) == "string" and #text > 0 and text:sub(-1) == "\n",
        "invalid NPY header: expected trailing newline")
    local trimmed = text:sub(1, -2):gsub("%s+$", "")
    assert(trimmed:sub(1, 1) == "{" and trimmed:sub(-1) == "}", "invalid NPY header dictionary")
    local body = trimmed:sub(2, -2)
    local index, entries = 1, {}
    local function skip()
        index = body:match("^%s*()", index)
    end
    skip()
    while index <= #body do
        local key, next_index = body:match("^'([^']+)'%s*:%s*()", index)
        assert(key ~= nil, "invalid NPY header dictionary")
        assert(entries[key] == nil, "duplicate NPY header key: " .. key)
        index = next_index
        local value
        local first = body:sub(index, index)
        if first == "'" then
            value, index = body:match("^'([^']*)'()", index)
            assert(value ~= nil, "invalid NPY header string value")
        elseif first == "(" then
            local closing = body:find(")", index, true)
            assert(closing ~= nil, "invalid NPY header shape")
            local inner = body:sub(index + 1, closing - 1)
            value, index = parse_shape(inner), closing + 1
        else
            local literal, next_pos = body:match("^(%a+)%s*()", index)
            assert(literal == "False" or literal == "True", "invalid NPY header value for " .. key)
            value, index = literal == "True", next_pos
        end
        entries[key] = value
        skip()
        if body:sub(index, index) == "," then
            index = index + 1
            skip()
        else
            assert(index > #body, "invalid NPY header dictionary separator")
        end
    end
    for key in pairs(entries) do
        assert(key == "descr" or key == "fortran_order" or key == "shape",
            "unknown NPY header key: " .. tostring(key))
    end
    assert(type(entries.descr) == "string", "NPY header is missing descr")
    assert(type(entries.fortran_order) == "boolean", "NPY header is missing fortran_order")
    assert(type(entries.shape) == "table", "NPY header is missing shape")
    return entries.descr, entries.fortran_order, entries.shape
end

local function descriptor(descr)
    assert(type(descr) == "string", "invalid NPY dtype descriptor")
    local endian, kind, width = descr:match("^([<|>])([fiu?b])(%d+)$")
    if not endian and descr:sub(1, 1) == "|" and descr:sub(2) == "?" then endian, kind, width = "|", "?", "1" end
    assert(endian ~= nil, "unsupported NPY dtype descriptor: " .. tostring(descr))
    if kind == "?" then kind, width = "b", "1" end
    local format = formats[kind .. width]
    assert(format ~= nil, "unsupported NPY dtype descriptor: " .. tostring(descr))
    return format, endian == ">"
end

local function path_argument(path)
    assert(type(path) == "string" and path ~= "" and not path:find("\0", 1, true),
        "expected an NPY file path")
    return path
end

local function read_magic(file)
    local version = file:read(8)
    assert(version ~= nil and #version == 8, "truncated NPY file")
    assert(version:sub(1, 6) == "\147NUMPY", "invalid NPY magic")
    local major, minor = version:byte(7), version:byte(8)
    return major, minor
end

local function header_length(file, major)
    if major == 1 then
        local raw = file:read(2)
        assert(raw ~= nil and #raw == 2, "truncated NPY header length")
        return raw:byte(1) + raw:byte(2) * 256
    elseif major == 2 or major == 3 then
        local raw = file:read(4)
        assert(raw ~= nil and #raw == 4, "truncated NPY header length")
        local b1, b2, b3, b4 = raw:byte(1), raw:byte(2), raw:byte(3), raw:byte(4)
        return b1 + b2 * 256 + b3 * 65536 + b4 * 16777216
    end
    error("unsupported NPY version " .. tostring(major), 0)
end

local function memory_file(content)
    local position = 1
    return {
        read = function(_, count)
            if count == nil then
                if position > #content then return "" end
                local chunk = content:sub(position)
                position = #content + 1
                return chunk
            end
            if position > #content then return nil end
            local chunk = content:sub(position, position + count - 1)
            position = position + #chunk
            return chunk
        end,
        seek = function(_, whence, offset)
            if whence == "end" then
                local total = #content
                position = total + 1
                return total
            elseif whence == "set" then
                position = assert(offset) + 1
                return offset
            elseif whence == nil then
                return position - 1
            end
            error("unsupported NPY seek", 0)
        end,
        close = function() return true end,
    }
end

local function reorder_payload(raw, shape, count, width, fortran, big_endian)
    if not fortran and not big_endian then return raw end
    if not fortran then
        local parts = {}
        for index = 0, count - 1 do
            parts[#parts + 1] = raw:sub(index * width + 1, index * width + width):reverse()
        end
        return table.concat(parts)
    end
    local rank = #shape
    local strides = {}
    if rank > 0 then
        strides[1] = 1
        for axis = 2, rank do strides[axis] = strides[axis - 1] * shape[axis - 1] end
    end
    local coordinates = {}
    for axis = 1, rank do coordinates[axis] = 0 end
    local parts = {}
    for linear = 0, count - 1 do
        local index = 0
        for axis = 1, rank do index = index + coordinates[axis] * strides[axis] end
        local chunk = raw:sub(index * width + 1, index * width + width)
        if big_endian then chunk = chunk:reverse() end
        parts[linear + 1] = chunk
        if rank > 0 then
            for axis = rank, 1, -1 do
                coordinates[axis] = coordinates[axis] + 1
                if coordinates[axis] < shape[axis] then break end
                coordinates[axis] = 0
            end
        end
    end
    return table.concat(parts)
end

local function parse_npy_stream(file, total, compressed, path, options)
    assert(total < 2^53, "NPY file exceeds exact integer range")
    assert(file:seek("set", 0))
    local major, minor = read_magic(file)
    assert((major == 1 or major == 2 or major == 3) and minor == 0,
        "unsupported NPY version " .. major .. "." .. minor)
    local length = header_length(file, major)
    assert(length > 0 and length <= max_header, "invalid NPY header length")
    local header = file:read(length)
    assert(header ~= nil and #header == length, "truncated NPY header")
    local descr, fortran, shape = parse_header(header)
    local format, big_endian = descriptor(descr)
    local _, count = layout.contiguous(shape)
    local data_size = count * format.bytes
    local offset = file:seek()
    assert(data_size >= 0 and offset + data_size == total,
        "NPY file size does not match shape")
    if not compressed and not fortran and not big_endian and options.mmap ~= false and options.mmap == true
        and format.reader == nil and not format.half and offset % format.bytes == 0 then
        local mapping = mapped_file.open(path)
        local mapped_ok, mapped = pcall(function()
            local item = dtype_api.resolve(format.dtype)
            local buffer = { data = ffi.cast(item.pointer, mapping:address(offset, data_size)),
                device = "cpu", dtype = format.dtype, version = 0, readonly = true, owner = mapping:retain() }
            return tensor.alias({ buffer = buffer }, shape, layout.contiguous(shape), 0, count)
        end)
        mapping:close()
        if not mapped_ok then error(mapped, 0) end
        return mapped, offset + data_size
    end
    local function bytes(byte_count)
        local chunk = file:read(byte_count)
        assert(chunk ~= nil and #chunk == byte_count, "truncated NPY data")
        return chunk
    end
    if fortran or big_endian then
        local raw = bytes(data_size)
        local ordered = reorder_payload(raw, shape, count, format.bytes, fortran, big_endian)
        local position = 1
        bytes = function(byte_count)
            assert(position + byte_count - 1 <= #ordered, "truncated NPY data")
            local chunk = ordered:sub(position, position + byte_count - 1)
            position = position + #chunk
            return chunk
        end
    end
    local value
    if format.half then
        value = payload.read_half_as_float(bytes, shape, data_size)
    elseif format.reader then
        value = format.reader(bytes, shape, data_size)
    else
        value = payload.read(bytes, shape, format.dtype, data_size)
    end
    return value, offset + data_size
end

local function parse_memory(content, options)
    local file = memory_file(content)
    local total = #content
    local ok, value, finish = pcall(parse_npy_stream, file, total, true, nil, options)
    file:close()
    if not ok then error(value, 0) end
    assert(finish == total, "NPY file has trailing data")
    return value
end

function npy.read(path, options)
    capture.require_eager("reading an NPY file")
    replay.reject("reading an NPY file")
    assert(ffi.abi("le"), "NPY requires a little-endian host")
    path = path_argument(path)
    if options == nil then options = {} end
    assert(type(options) == "table", "npy read options must be a table")
    for key in pairs(options) do
        assert(key == "device" or key == "dtype" or key == "mmap", "unknown npy read option: " .. tostring(key))
    end
    assert(options.mmap == nil or type(options.mmap) == "boolean", "npy read mmap must be a boolean")
    local target_device = device_api.normalize(options.device)
    local target_dtype = options.dtype ~= nil and dtype_api.resolve(options.dtype).name or nil
    local probe = assert(io.open(path, "rb"), "cannot open NPY file: " .. path)
    local raw_magic = probe:read(2)
    probe:close()
    local compressed = raw_magic == gzip.magic
    local file
    if compressed then
        local reader = gzip.open(path, {
            zlib = "gzip NPY source requires zlib (libz)",
            open = "cannot open NPY file: ",
            truncated = "truncated gzip NPY file",
            read = "cannot read NPY file",
            seek = "cannot seek NPY file",
            closed = "gzip NPY reader is closed",
        })
        local chunks = {}
        local read_ok, problem = pcall(function()
            while true do
                local chunk = reader:read(65536)
                if chunk == "" then break end
                chunks[#chunks + 1] = chunk
            end
        end)
        reader:close()
        if not read_ok then error(problem, 0) end
        file = memory_file(table.concat(chunks))
    else
        file = assert(io.open(path, "rb"), "cannot open NPY file: " .. path)
    end
    local ok, result, finish, size = pcall(function()
        local total = assert(file:seek("end"))
        local value, ending = parse_npy_stream(file, total, compressed, path, options)
        return value, ending, total
    end)
    file:close()
    if not ok then error(result, 0) end
    assert(finish == size, "NPY file has trailing data")
    if target_dtype ~= nil and result:dtype() ~= target_dtype then
        result = result:cast(target_dtype)
    end
    if target_device ~= "cpu" then result = result:to(target_device) end
    return result
end

local crc_table
local function crc32(data)
    if not crc_table then
        crc_table = {}
        for byte = 0, 255 do
            local crc = byte
            for _ = 1, 8 do
                local mask = bit.band(crc, 1) == 0 and 0 or 0xedb88320
                crc = bit.bxor(bit.rshift(crc, 1), mask)
            end
            crc_table[byte] = crc
        end
    end
    local crc = 0xffffffff
    for index = 1, #data do
        local key = bit.band(bit.bxor(crc, data:byte(index)), 255)
        crc = bit.bxor(bit.rshift(crc, 8), crc_table[key])
    end
    return bit.bxor(crc, 0xffffffff) % 4294967296
end

local function pack16(value)
    return string.char(value % 256, math.floor(value / 256) % 256)
end

local function pack32(value)
    return string.char(value % 256, math.floor(value / 256) % 256,
        math.floor(value / 65536) % 256, math.floor(value / 16777216) % 256)
end

function npy.read_npz(path, options)
    capture.require_eager("reading an NPZ archive")
    replay.reject("reading an NPZ archive")
    assert(ffi.abi("le"), "NPY requires a little-endian host")
    path = path_argument(path)
    if options == nil then options = {} end
    assert(type(options) == "table", "npz read options must be a table")
    for key in pairs(options) do
        assert(key == "device" or key == "dtype" or key == "names" or key == "max_bytes"
            or key == "with_comment", "unknown npz read option: " .. tostring(key))
    end
    assert(options.with_comment == nil or type(options.with_comment) == "boolean",
        "npz read with_comment must be a boolean")
    local target_device = device_api.normalize(options.device)
    local target_dtype = options.dtype ~= nil and dtype_api.resolve(options.dtype).name or nil
    local budget, wanted = options.max_bytes, nil
    assert(budget == nil or (type(budget) == "number" and budget >= 0 and budget < 2^53 and budget % 1 == 0),
        "npz read max_bytes must be a non-negative exact integer")
    if options.names ~= nil then
        assert(type(options.names) == "table" and not getmetatable(options.names), "npz read names must be a dense array")
        local count = 0
        wanted = {}
        for index, name in pairs(options.names) do
            assert(type(index) == "number" and index >= 1 and index <= #options.names and index % 1 == 0,
                "npz read names must be a dense array")
            assert(type(name) == "string" and name ~= "" and not name:find("\0", 1, true), "invalid npz read name")
            assert(not wanted[name], "duplicate npz read name: " .. name)
            wanted[name], count = true, count + 1
        end
        assert(count == #options.names, "npz read names must be a dense array")
    end
    local comment
    local archive_results = checkpoint_file.with_file(path, "rb", function(file)
        local entries, existing, footer_comment = archive.entries(file)
        comment = footer_comment
        for name in pairs(wanted or {}) do assert(existing[name], "NPZ entry not found: " .. name) end
        local selected, decoded = {}, 0
        for _, entry in ipairs(entries) do
            if not wanted or wanted[entry.key] then
                selected[#selected + 1] = entry
                decoded = decoded + entry.decoded
            end
        end
        assert(not budget or decoded <= budget, "NPZ selected entries exceed max_bytes")
        local results = {}
        for _, entry in ipairs(selected) do
            local content = archive.read_entry(file, entry)
            if entry.method == 8 then
                content = gzip.inflate_raw(content, entry.decoded, { zlib = "compressed NPZ archives require zlib (libz)" })
            end
            assert(crc32(content) == entry.checksum, "NPZ entry CRC mismatch: " .. entry.key)
            local value = parse_memory(content, {})
            if target_dtype ~= nil and value:dtype() ~= target_dtype then value = value:cast(target_dtype) end
            if target_device ~= "cpu" then value = value:to(target_device) end
            results[entry.key] = value
        end
        return results
    end)
    if not options.with_comment then return archive_results end
    return archive_results, comment
end

local function shape_literal(shape)
    if #shape == 0 then return "()" end
    local parts = {}
    for index, extent in ipairs(shape) do parts[index] = string.format("%.0f", extent) end
    if #parts == 1 then return "(" .. parts[1] .. ",)" end
    return "(" .. table.concat(parts, ", ") .. ")"
end

local function header_bytes(header)
    local padding = (64 - ((10 + #header + 1) % 64)) % 64
    local size = #header + 1 + padding
    if size <= 65535 then
        local padded = header .. string.rep(" ", padding) .. "\n"
        return "\147NUMPY\1\0" .. string.char(size % 256, math.floor(size / 256) % 256) .. padded
    end
    padding = (64 - ((12 + #header + 1) % 64)) % 64
    local padded = header .. string.rep(" ", padding) .. "\n"
    local length = #padded
    assert(length <= 4294967295, "NPY header exceeds version 2 size limit")
    return "\147NUMPY\2\0" .. string.char(length % 256, math.floor(length / 256) % 256,
        math.floor(length / 65536) % 256, math.floor(length / 16777216) % 256) .. padded
end

local function pack_header(shape, descr, fortran)
    local header = "{'descr': '" .. descr .. "', 'fortran_order': "
        .. (fortran and "True" or "False") .. ", 'shape': " .. shape_literal(shape) .. ", }"
    return header_bytes(header)
end

local function encode_payload(raw, shape, count, width, fortran, big_endian)
    if not fortran and not big_endian then return raw end
    if not fortran then
        if width == 1 then return raw end
        local parts = {}
        for index = 0, count - 1 do
            parts[#parts + 1] = raw:sub(index * width + 1, index * width + width):reverse()
        end
        return table.concat(parts)
    end
    local rank = #shape
    local strides = {}
    if rank > 0 then
        strides[1] = 1
        for axis = 2, rank do strides[axis] = strides[axis - 1] * shape[axis - 1] end
    end
    local coordinates = {}
    for axis = 1, rank do coordinates[axis] = 0 end
    local parts = {}
    for linear = 0, count - 1 do
        local target = 0
        for axis = 1, rank do target = target + coordinates[axis] * strides[axis] end
        local chunk = raw:sub(linear * width + 1, linear * width + width)
        if big_endian then chunk = chunk:reverse() end
        parts[target + 1] = chunk
        if rank > 0 then
            for axis = rank, 1, -1 do
                coordinates[axis] = coordinates[axis] + 1
                if coordinates[axis] < shape[axis] then break end
                coordinates[axis] = 0
            end
        end
    end
    return table.concat(parts)
end

local function encoding_options(options, label, allow_compression)
    local fortran = options.fortran_order
    if fortran == nil then fortran = false end
    assert(type(fortran) == "boolean", label .. " fortran_order must be a boolean")
    local byte_order = options.byte_order == nil and "little" or options.byte_order
    assert(byte_order == "little" or byte_order == "big", label .. " byte_order must be little or big")
    local compression_level
    if allow_compression then
        compression_level = options.compression_level == nil and 6 or options.compression_level
        assert(type(compression_level) == "number" and compression_level >= 0 and compression_level <= 9
            and compression_level % 1 == 0, label .. " compression_level must be an exact integer from 0 through 9")
    end
    return fortran, byte_order, compression_level
end

function npy.write(path, value, options)
    capture.require_eager("writing an NPY file")
    replay.reject("writing an NPY file")
    assert(ffi.abi("le"), "NPY requires a little-endian host")
    path = path_argument(path)
    local state = assert(tensor.state(value), "npy.write expects a tensor")
    if options == nil then options = {} end
    assert(type(options) == "table", "npy write options must be a table")
    for key in pairs(options) do
        assert(key == "overwrite" or key == "gzip" or key == "fortran_order" or key == "byte_order"
            or key == "compression_level", "unknown npy write option: " .. tostring(key))
    end
    assert(options.overwrite == nil or type(options.overwrite) == "boolean",
        "npy write overwrite must be a boolean")
    assert(options.gzip == nil or type(options.gzip) == "boolean", "npy write gzip must be a boolean")
    local fortran, byte_order, compression_level = encoding_options(options, "npy write", true)
    assert(not options.compression_level or options.gzip == true,
        "npy write compression_level requires gzip=true")
    local descr = write_tags[state.buffer.dtype]
    assert(descr ~= nil, "NPY cannot write " .. tostring(state.buffer.dtype) .. " tensors")
    if byte_order == "big" and descr:sub(1, 1) == "<" then descr = ">" .. descr:sub(2) end
    local destination = checkpoint_file.destination(path)
    local overwrite = options.overwrite == true
    if not overwrite then checkpoint_file.require_new(destination) end
    local function serialize(file)
        local header = pack_header(state.shape, descr, fortran)
        local output = value
        if state.buffer.device ~= "cpu" or not layout.is_contiguous(state) then
            output = value:detach():contiguous():to("cpu")
        end
        if fortran or byte_order == "big" then
            local chunks = {}
            payload.write({
                write = function(_, ...)
                    for index = 1, select("#", ...) do chunks[#chunks + 1] = select(index, ...) end
                    return true
                end,
            }, output)
            local transformed = encode_payload(table.concat(chunks), state.shape, state.count,
                dtype_api.resolve(state.buffer.dtype).bytes, fortran, byte_order == "big")
            assert(file:write(header, transformed))
        else
            assert(file:write(header))
            payload.write(file, output)
        end
    end
    if options.gzip == true then
        checkpoint_file.atomic_write_with_path(destination, function(_, temporary)
            local writer = gzip.writer(temporary, {
                zlib = "gzip NPY output requires zlib (libz)",
                open = "cannot open NPY file: ",
                write = "cannot write NPY file",
                close = "cannot close NPY file",
            }, compression_level)
            local ok, problem = pcall(function()
                serialize({
                    write = function(_, ...)
                        local count = select("#", ...)
                        if count == 0 then return true end
                        local parts = {}
                        for index = 1, count do
                            local part = select(index, ...)
                            assert(type(part) == "string", "NPY write expects strings")
                            parts[index] = part
                        end
                        return writer:write(table.concat(parts))
                    end,
                })
            end)
            local closed, close_problem = pcall(writer.close, writer)
            if not ok then error(problem, 0) end
            if not closed then error(close_problem, 0) end
        end, overwrite, true)
    else
        checkpoint_file.atomic_write(destination, serialize, overwrite, true)
    end
    return destination
end

function npy.write_npz(path, values, options)
    capture.require_eager("writing an NPZ archive")
    replay.reject("writing an NPZ archive")
    assert(ffi.abi("le"), "NPY requires a little-endian host")
    path = path_argument(path)
    assert(type(values) == "table" and getmetatable(values) == nil,
        "npz write values must be a plain table")
    if options == nil then options = {} end
    assert(type(options) == "table", "npz write options must be a table")
    for key in pairs(options) do
        assert(key == "overwrite" or key == "compressed" or key == "compression_level"
            or key == "fortran_order" or key == "byte_order" or key == "comment",
            "unknown npz write option: " .. tostring(key))
    end
    assert(options.overwrite == nil or type(options.overwrite) == "boolean",
        "npz write overwrite must be a boolean")
    assert(options.compressed == nil or type(options.compressed) == "boolean",
        "npz write compressed must be a boolean")
    local compressed_output = options.compressed == true
    local fortran, byte_order, compression_level = encoding_options(options, "npz write", true)
    assert(not options.compression_level or compressed_output,
        "npz write compression_level requires compressed=true")
    local comment = options.comment == nil and "" or options.comment
    assert(type(comment) == "string" and #comment <= 65535, "npz write comment must be a string up to 65535 bytes")
    local names = {}
    for name in pairs(values) do
        assert(type(name) == "string" and name ~= "" and not name:find("\0", 1, true),
            "npz write names must be nonempty strings without NUL bytes")
        assert(#name + 4 <= 65535, "NPZ entry name is too long")
        names[#names + 1] = name
    end
    assert(#names < 65535, "NPZ archive has too many entries")
    table.sort(names)
    local destination = checkpoint_file.destination(path)
    local overwrite = options.overwrite == true
    if not overwrite then checkpoint_file.require_new(destination) end

    local function encode_member(value)
        local state = assert(tensor.state(value), "npz write values must be tensors")
        local descr = write_tags[state.buffer.dtype]
        assert(descr ~= nil, "NPZ cannot write " .. tostring(state.buffer.dtype) .. " tensors")
        if byte_order == "big" and descr:sub(1, 1) == "<" then descr = ">" .. descr:sub(2) end
        local header = pack_header(state.shape, descr, fortran)
        local output = value
        if state.buffer.device ~= "cpu" or not layout.is_contiguous(state) then
            output = value:detach():contiguous():to("cpu")
        end
        local chunks = {}
        payload.write({
            write = function(_, ...)
                for index = 1, select("#", ...) do
                    chunks[#chunks + 1] = select(index, ...)
                end
                return true
            end,
        }, output)
        local raw = table.concat(chunks)
        if fortran or byte_order == "big" then
            raw = encode_payload(raw, state.shape, state.count,
                dtype_api.resolve(state.buffer.dtype).bytes, fortran, byte_order == "big")
        end
        return header .. raw
    end

    checkpoint_file.atomic_write(destination, function(file)
        local central, offset, directory_size = {}, 0, 0
        for index, name in ipairs(names) do
            local raw = encode_member(values[name])
            local stored = compressed_output and gzip.deflate_raw(raw, compression_level, {
                zlib = "compressed NPZ archives require zlib (libz)",
            }) or raw
            local method, filename = compressed_output and 8 or 0, name .. ".npy"
            local utf8 = name:find("[\128-\255]") and pcall(json.encode, name)
            local flags = utf8 and 0x0800 or 0
            assert(#raw < 4294967295 and #stored < 4294967295, "NPZ entry exceeds ZIP32 size limit")
            local common = pack16(20) .. pack16(flags) .. pack16(method) .. pack16(0) .. pack16(0x21)
                .. pack32(crc32(raw)) .. pack32(#stored) .. pack32(#raw) .. pack16(#filename) .. pack16(0)
            local local_header = "PK\3\4" .. common .. filename
            central[index] = "PK\1\2" .. pack16(20) .. common .. pack16(0) .. pack16(0) .. pack16(0)
                .. pack32(0) .. pack32(offset) .. filename
            offset = offset + #local_header + #stored
            directory_size = directory_size + #central[index]
            assert(offset < 4294967295 and directory_size < 4294967295, "NPZ archive exceeds ZIP32 size limit")
            assert(file:write(local_header, stored))
        end
        for _, entry in ipairs(central) do assert(file:write(entry)) end
        local eocd = "PK\5\6" .. pack16(0) .. pack16(0) .. pack16(#names) .. pack16(#names)
            .. pack32(directory_size) .. pack32(offset) .. pack16(#comment) .. comment
        assert(file:write(eocd))
    end, overwrite, true)
    return destination
end

return npy
