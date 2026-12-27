-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local files = require("snowmoon.core.checkpoint_file")
local dtype = require("snowmoon.core.dtype")
local json = require("snowmoon.checkpoint.header_json")
local safetensors = require("snowmoon.checkpoint.safetensors")
local shard_transaction = require("snowmoon.checkpoint.shard_transaction")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local sharded = {}
local max_index = 100000000
local invalid_shard_characters = "[\\:%c]"
local default_max_shard_size = 10 * 1024 * 1024 * 1024
local supported_dtypes = {
    float32 = true, float64 = true, float16 = true, bfloat16 = true,
    int32 = true, int64 = true, bool = true,
}

local function read_index(path, selected_name)
    local index = files.with_file(path, "rb", function(file)
        local length = assert(file:seek("end"))
        assert(length <= max_index, "Safetensors index exceeds size limit")
        assert(file:seek("set", 0))
        local contents = file:read(length)
        assert(contents and #contents == length, "truncated Safetensors index " .. path)
        local ok, result = pcall(json.decode, contents, true)
        assert(ok, "invalid Safetensors index " .. path .. ": " .. tostring(result))
        return result
    end)
    assert(getmetatable(index.weight_map) == json.object and next(index.weight_map),
        "expected a nonempty Safetensors index weight_map")
    local metadata = index.metadata
    if metadata ~= nil then
        assert(getmetatable(metadata) == json.object, "expected a Safetensors index metadata object")
        setmetatable(metadata, nil)
    end

    local directory = path:match("^(.*/)")
    local selected_file = index.weight_map[selected_name]
    local by_filename, by_name, shards, names = {}, {}, {}, {}
    for name, filename in pairs(index.weight_map) do
        assert(type(filename) == "string" and filename:lower():sub(-12) == ".safetensors"
            and filename:sub(1, 1) ~= "/" and not filename:find(invalid_shard_characters)
            and not filename:find("//", 1, true),
            "invalid Safetensors shard path for " .. name)
        for segment in filename:gmatch("[^/]+") do
            assert(segment ~= "." and segment ~= "..", "invalid Safetensors shard path for " .. name)
        end
        if selected_name == nil or filename == selected_file then
            local shard = by_filename[filename]
            if not shard then
                shard = { path = directory .. filename, names = {} }
                by_filename[filename] = shard
                shards[#shards + 1] = shard
            end
            shard.names[#shard.names + 1] = name
            if selected_name == nil then
                by_name[name] = shard
                names[#names + 1] = name
            end
        end
    end
    table.sort(names)
    table.sort(shards, function(a, b) return a.path < b.path end)
    for _, shard in ipairs(shards) do table.sort(shard.names) end
    return shards, by_name, names, metadata or {}
end

local function check_shard(shard, actual)
    for index, name in ipairs(shard.names) do
        assert(actual[index] == name, "Safetensors index expected tensor " .. name .. " in shard " .. shard.path
            .. ", found " .. (actual[index] or "end of shard"))
    end
    assert(#actual == #shard.names, "unlisted Safetensors tensor " .. (actual[#shard.names + 1] or "")
        .. " in shard " .. shard.path)
end

local function shard_reader(file, shard, widen_half)
    local read, actual, _, inspect = safetensors.reader(file, widen_half)
    check_shard(shard, actual)
    return read, inspect
end

local function selected_shard(path, name)
    local shards = read_index(files.destination(path), name)
    return assert(shards[1], "missing Safetensors tensor " .. name)
end

function sharded.read_tensor(path, name, widen_half, mmap, options)
    local shard = selected_shard(path, name)
    if mmap then
        local read, actual, _, close = safetensors.mmap_reader(shard.path, widen_half)
        local ok, result = pcall(function()
            check_shard(shard, actual)
            return read(name, options)
        end)
        close()
        if not ok then error(result, 0) end
        return result
    end
    return files.with_file(shard.path, "rb", function(file)
        local read = shard_reader(file, shard, widen_half)
        return read(name, options)
    end)
end

function sharded.tensor_info(path, name, widen_half, options)
    local shard = selected_shard(path, name)
    return files.with_file(shard.path, "rb", function(file)
        local _, inspect = shard_reader(file, shard, widen_half)
        return inspect(name, options)
    end)
end

local function with_shards(path, widen_half, operation)
    local shards, by_name, names, metadata = read_index(files.destination(path))
    for _, shard in ipairs(shards) do
        files.with_file(shard.path, "rb", function(file) shard_reader(file, shard, widen_half) end)
    end

    local active, file, read_tensor
    local function close_shard()
        local previous = file
        active, file, read_tensor = nil, nil, nil
        if previous then return previous:close() end
        return true
    end
    local function read(name, options)
        assert(by_name, "Safetensors reader is closed")
        assert(type(name) == "string", "expected a Safetensors tensor name")
        local shard = assert(by_name[name], "missing Safetensors tensor " .. name)
        if active ~= shard then
            assert(close_shard())
            file = assert(io.open(shard.path, "rb"))
            read_tensor = shard_reader(file, shard, widen_half)
            active = shard
        end
        return read_tensor(name, options)
    end
    local ok, result = pcall(operation, read, names, metadata, shards)
    by_name = nil
    local closed, problem = close_shard()
    if not ok then error(result, 0) end
    assert(closed, problem)
    return result
end

local function with_shards_mmap(path, widen_half, operation)
    local shards, by_name, names, metadata = read_index(files.destination(path))
    local readers = {}
    local ok, result = pcall(function()
        for _, shard in ipairs(shards) do
            local read, actual, _, close = safetensors.mmap_reader(shard.path, widen_half)
            shard.close = close
            check_shard(shard, actual)
            readers[shard] = read
        end
        local function read(name, options)
            assert(by_name, "Safetensors reader is closed")
            assert(type(name) == "string", "expected a Safetensors tensor name")
            local shard = assert(by_name[name], "missing Safetensors tensor " .. name)
            return readers[shard](name, options)
        end
        return operation(read, names, metadata, shards)
    end)
    by_name, readers = nil, nil
    for _, shard in ipairs(shards) do
        if shard.close then shard.close() end
    end
    if not ok then error(result, 0) end
    return result
end

function sharded.read_mmap(path, widen_half)
    return with_shards_mmap(path, widen_half, function(read, _, metadata, shards)
        local tensors = {}
        for _, shard in ipairs(shards) do
            for _, name in ipairs(shard.names) do tensors[name] = read(name) end
        end
        return { tensors = tensors, metadata = metadata }
    end)
end

function sharded.with_reader_mmap(path, widen_half, operation)
    return with_shards_mmap(path, widen_half, function(read, names, metadata)
        return operation(read, names, metadata)
    end)
end

function sharded.read(path, widen_half)
    local shards, _, _, metadata = read_index(files.destination(path))
    local tensors = {}
    for _, shard in ipairs(shards) do
        files.with_file(shard.path, "rb", function(file)
            local read = shard_reader(file, shard, widen_half)
            for _, name in ipairs(shard.names) do tensors[name] = read(name) end
        end)
    end
    return { tensors = tensors, metadata = metadata }
end

function sharded.with_reader(path, widen_half, operation)
    return with_shards(path, widen_half, function(read, names, metadata)
        return operation(read, names, metadata)
    end)
end



local function sorted_names(tensors)
    local names = {}
    for name in pairs(tensors) do
        assert(type(name) == "string", "expected string Safetensors names")
        names[#names + 1] = name
    end
    table.sort(names)
    return names
end

function sharded.write(path, tensors, options)
    assert(type(path) == "string" and not path:find("\0", 1, true), "expected a Safetensors index path")
    assert(type(tensors) == "table" and getmetatable(tensors) == nil, "expected a plain named tensor table")
    assert(next(tensors) ~= nil, "Safetensors sharded write requires at least one tensor")
    assert(options == nil or type(options) == "table", "expected Safetensors write options")
    options = options or {}
    for key, value in pairs(options) do
        assert(key == "overwrite" or key == "metadata" or key == "max_shard_size",
            "invalid Safetensors write option: " .. tostring(key))
        if key == "overwrite" then assert(type(value) == "boolean", "Safetensors overwrite must be a boolean") end
        if key == "metadata" then assert(type(value) == "table", "expected Safetensors string metadata") end
        if key == "max_shard_size" then
            assert(type(value) == "number" and value == value and value >= 1
                and value < 2^53 and value % 1 == 0,
                "Safetensors max_shard_size must be a positive exact integer")
        end
    end
    local metadata, shard_metadata = options.metadata, nil
    if metadata ~= nil then
        for key, value in pairs(metadata) do
            assert(type(key) == "string", "expected Safetensors string metadata")
            if key == "total_size" then
                assert(type(value) == "number" and value == value and value >= 0
                    and value < 2^53 and value % 1 == 0,
                    "Safetensors index metadata total_size must be a non-negative exact integer")
            else
                assert(type(value) == "string", "expected Safetensors string metadata")
                shard_metadata = shard_metadata or {}
                shard_metadata[key] = value
            end
        end
        if shard_metadata ~= nil and next(shard_metadata) == nil then shard_metadata = nil end
    end
    local names = sorted_names(tensors)
    local sizes, total_bytes = {}, 0
    for _, name in ipairs(names) do
        assert(name ~= "__metadata__", "reserved Safetensors tensor name: __metadata__")
        local state = assert(tensor.state(tensors[name]), "expected tensor for " .. name)
        assert(supported_dtypes[state.buffer.dtype], "unsupported Safetensors dtype for " .. name)
        local bytes = state.count * dtype.resolve(state.buffer.dtype).bytes
        assert(bytes < 2^53 and total_bytes + bytes < 2^53,
            "Safetensors payload exceeds exact integer range")
        sizes[name] = bytes
        total_bytes = total_bytes + bytes
    end
    local max_shard_size = options.max_shard_size or default_max_shard_size
    local shards = {}
    for _, name in ipairs(names) do
        local current = shards[#shards]
        local bytes = sizes[name]
        if current == nil or (#current.names > 0 and current.bytes + bytes > max_shard_size) then
            current = { names = {}, tensors = {}, bytes = 0 }
            shards[#shards + 1] = current
        end
        current.names[#current.names + 1] = name
        current.tensors[name] = tensors[name]
        current.bytes = current.bytes + bytes
    end
    local destination = files.destination(path)
    local directory, filename = destination:match("^(.*)/([^/]+)$")
    local suffix = ".safetensors.index.json"
    assert(filename:lower():sub(-#suffix) == suffix, "expected a .safetensors.index.json output path")
    local stem = filename:sub(1, #filename - #suffix)
    assert(stem ~= "", "Safetensors index filename must include a prefix")
    assert(not stem:find(invalid_shard_characters), "invalid Safetensors shard path for index " .. destination)
    local overwrite = options.overwrite == true
    if overwrite then
        assert(not files.is_directory(destination), "Safetensors index destination is a directory: " .. destination)
    else
        files.require_new(destination)
    end
    local metadata_entries = {}
    if shard_metadata ~= nil then
        for _, key in ipairs(sorted_names(shard_metadata)) do
            metadata_entries[#metadata_entries + 1] = json.quote(key) .. ":" .. json.quote(shard_metadata[key])
        end
    end
    metadata_entries[#metadata_entries + 1] = '"total_size":' .. ("%.0f"):format(total_bytes)
    local index_start = '{"metadata":{' .. table.concat(metadata_entries, ",") .. '},"weight_map":{'
    local index_end = '}}\n'
    shard_transaction.write(destination, stem, #shards, overwrite, function(tx)
        files.atomic_write_with_path(destination, function(file)
            local weight_map = {}
            for index, shard in ipairs(shards) do
                local name = tx:shard_name(index)
                shard.path = directory .. "/" .. name
                files.require_new(shard.path)
                for _, tensor_name in ipairs(shard.names) do weight_map[tensor_name] = name end
            end
            local weight_entries = {}
            local index_size = #index_start + #index_end + #names - 1
            for _, name in ipairs(names) do
                local entry = json.quote(name) .. ":" .. json.quote(weight_map[name])
                index_size = index_size + #entry
                assert(index_size <= max_index, "Safetensors index exceeds size limit")
                weight_entries[#weight_entries + 1] = entry
            end
            assert(file:write(index_start, table.concat(weight_entries, ","), index_end))
            assert(file:flush())
            for index, shard in ipairs(shards) do
                files.atomic_write(shard.path, function(shard_file)
                    tape.no_grad(safetensors.write, shard_file, shard.tensors, shard_metadata)
                end, false, true, nil, {
                    directory = tx.payload,
                    before_publish = function(temporary) tx:link_owner(index, temporary) end,
                })
            end
        end, overwrite, true, function() tx.published = true end, {
            directory = tx.payload,
            before_publish = function() tx:seal() end,
        })
    end)
end

return sharded
