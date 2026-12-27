-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local json = require("snowmoon.core.json")
local fingerprint = require("snowmoon.data.fingerprint")
local array = require("snowmoon.data.array")
local replay = require("snowmoon.core.replay")
local gzip = require("snowmoon.data.gzip")

local function normalize(value, depth)
    assert(depth <= 95, "JSON source value is nested too deeply")
    if type(value) ~= "table" then return value end
    if value == json.null then return value end
    local result = {}
    for key, entry in pairs(value) do
        local next_key = key
        result[next_key] = normalize(entry, depth + 1)
    end
    return result
end

return function(path, options)
    capture.require_eager("opening a JSON source")
    replay.reject("opening a JSON source")
    assert(type(path) == "string" and path ~= "" and not path:find("\0", 1, true),
        "JSON source path must be a nonempty string")
    if options == nil then options = {} end
    assert(type(options) == "table", "JSON source options must be a table")
    for key in pairs(options) do
        assert(key == "max_depth", "unknown JSON source option: " .. tostring(key))
    end
    local decode_options
    if options.max_depth ~= nil then decode_options = { max_depth = options.max_depth } end
    local probe = assert(io.open(path, "rb"), "cannot read JSON source: " .. path)
    local magic = probe:read(2)
    probe:close()
    local content
    if magic == gzip.magic then
        local reader = gzip.open(path, {
            zlib = "JSON gzip source requires zlib (libz)",
            open = "cannot read JSON source: ",
            truncated = "truncated JSON gzip source",
            read = "cannot read JSON source",
            seek = "cannot seek JSON gzip source",
            closed = "JSON gzip reader is closed",
        })
        local chunks = {}
        local ok, problem = pcall(function()
            while true do
                local chunk = reader:read(65536)
                if chunk == "" then break end
                chunks[#chunks + 1] = chunk
            end
        end)
        reader:close()
        if not ok then error(problem, 0) end
        content = table.concat(chunks)
    else
        local file = assert(io.open(path, "rb"), "cannot read JSON source: " .. path)
        local ok, value = pcall(function() return file:read("*a") end)
        local closed, problem = file:close()
        if not ok then error(value, 0) end
        assert(closed, problem)
        assert(value ~= nil, "cannot read JSON source: " .. path)
        content = value
    end
    local delivered = false
    local digest = fingerprint(function()
        if delivered then return nil end
        delivered = true
        return content
    end)
    local decoded = json.decode(content, decode_options)
    assert(type(decoded) == "table" and getmetatable(decoded) == json.array,
        "JSON source must contain a top-level array")
    local values = {}
    for index = 1, #decoded do values[index] = normalize(decoded[index], 0) end
    local prefix = magic == gzip.magic and "json-gzip-v1:" or "json-v1:"
    return array(values, { fingerprint = prefix .. digest })
end
