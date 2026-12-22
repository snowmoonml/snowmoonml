-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.checkpoint.header_json")
local safetensors = require("snowmoon.checkpoint.safetensors")

local sharded = {}
local max_index = 100000000

local function read_index(path)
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
    local by_filename, by_name, shards, names = {}, {}, {}, {}
    for name, filename in pairs(index.weight_map) do
        assert(type(filename) == "string" and filename:lower():sub(-12) == ".safetensors"
            and filename:sub(1, 1) ~= "/" and not filename:find("[\\:%c]") and not filename:find("//", 1, true),
            "invalid Safetensors shard path for " .. name)
        for segment in filename:gmatch("[^/]+") do
            assert(segment ~= "." and segment ~= "..", "invalid Safetensors shard path for " .. name)
        end
        local shard = by_filename[filename]
        if not shard then
            shard = { path = directory .. filename, names = {} }
            by_filename[filename] = shard
            shards[#shards + 1] = shard
        end
        shard.names[#shard.names + 1] = name
        by_name[name] = shard
        names[#names + 1] = name
    end
    table.sort(names)
    table.sort(shards, function(a, b) return a.path < b.path end)
    for _, shard in ipairs(shards) do table.sort(shard.names) end
    return shards, by_name, names, metadata or {}
end

local function shard_reader(file, shard, widen_half)
    local read, actual = safetensors.reader(file, widen_half)
    for index, name in ipairs(shard.names) do
        assert(actual[index] == name, "Safetensors index expected tensor " .. name .. " in shard " .. shard.path
            .. ", found " .. (actual[index] or "end of shard"))
    end
    assert(#actual == #shard.names, "unlisted Safetensors tensor " .. (actual[#shard.names + 1] or "")
        .. " in shard " .. shard.path)
    return read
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

function sharded.read(path, widen_half)
    return with_shards(path, widen_half, function(read, _, metadata, shards)
        local tensors = {}
        for _, shard in ipairs(shards) do
            for _, name in ipairs(shard.names) do tensors[name] = read(name) end
        end
        return { tensors = tensors, metadata = metadata }
    end)
end

function sharded.with_reader(path, widen_half, operation)
    return with_shards(path, widen_half, function(read, names, metadata)
        return operation(read, names, metadata)
    end)
end

return sharded
