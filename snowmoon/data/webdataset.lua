-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local gzip = require("snowmoon.data.gzip")
local identify = require("snowmoon.data.fingerprint")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")

local methods = {}
local fields = { fingerprint = true, fields = true }
local metatable = { __index = methods }

local function parse_octal(raw, label, path)
    local text = raw:match("^([^%z]*)") or ""
    text = text:gsub("^%s+", ""):gsub("%s+$", "")
    assert(text:match("^[0-7]+$") ~= nil, "invalid WebDataset tar " .. label .. " in " .. path)
    return tonumber(text, 8)
end

local function header_text(raw)
    local ending = raw:find("\0", 1, true)
    return ending and raw:sub(1, ending - 1) or raw
end

local function valid_header(block, path)
    assert(#block == 512, "truncated WebDataset tar header in " .. path)
    local checksum_text = header_text(block:sub(149, 156)):gsub("^%s+", ""):gsub("%s+$", "")
    assert(checksum_text:match("^[0-7]+$") ~= nil, "invalid WebDataset tar checksum in " .. path)
    local expected = tonumber(checksum_text, 8)
    local sum = 0
    for index = 1, 512 do
        local byte = block:byte(index)
        if index >= 149 and index <= 156 then byte = 32 end
        sum = sum + byte
    end
    assert(sum == expected, "invalid WebDataset tar checksum in " .. path)
    return expected
end

local function parse_pax(content, path)
    local values, position = {}, 1
    while position <= #content do
        local space = content:find(" ", position, true)
        assert(space ~= nil, "invalid WebDataset PAX header in " .. path)
        local length = tonumber(content:sub(position, space - 1))
        assert(length ~= nil and length > 0 and length % 1 == 0
            and position + length - 1 <= #content, "invalid WebDataset PAX header in " .. path)
        local record = content:sub(space + 1, position + length - 2)
        local key, value = record:match("^([^=]+)=(.*)$")
        assert(key ~= nil and value ~= nil, "invalid WebDataset PAX record in " .. path)
        values[key] = value
        position = position + length
    end
    return values
end

local function plain_reader(path)
    local file = assert(io.open(path, "rb"), "cannot open WebDataset shard: " .. path)
    local size = assert(file:seek("end"))
    assert(file:seek("set", 0) == 0)
    local reader = { gzip = false, offset = 0 }
    function reader.read(count)
        if reader.offset + count > size then
            local available = math.max(0, size - reader.offset)
            local value = available > 0 and assert(file:read(available)) or ""
            reader.offset = reader.offset + #value
            return value
        end
        local value = count > 0 and assert(file:read(count)) or ""
        reader.offset = reader.offset + #value
        return value
    end
    function reader.skip(count)
        if reader.offset + count > size then return false end
        reader.offset = reader.offset + count
        assert(file:seek("set", reader.offset) == reader.offset)
        return true
    end
    function reader.close()
        if file ~= nil then file:close() file = nil end
    end
    return reader
end

local function stream_reader(path)
    local probe = assert(io.open(path, "rb"), "cannot open WebDataset shard: " .. path)
    local magic = probe:read(2)
    probe:close()
    if magic == gzip.magic then
        local stream = gzip.open(path)
        local reader = { gzip = true, offset = 0 }
        function reader.read(count) return stream:read(count) end
        function reader.skip(count) return stream:skip(count) end
        function reader.close() stream:close() end
        return reader
    end
    return plain_reader(path)
end

local function scan_shard(path, samples, records, seen)
    local reader = stream_reader(path)
    local ok, issue = pcall(function()
        local position, pending_pax, pending_name, global_pax = 0, nil, nil, {}
        while true do
            local block = reader.read(512)
            if #block == 0 then break end
            assert(#block == 512, "truncated WebDataset tar header in " .. path)
            if block == string.rep("\0", 512) then
                -- Read through the gzip trailer so zlib checks the checksum and decoded size.
                if reader.gzip then
                    while reader.skip(65536) do end
                end
                break
            end
            valid_header(block, path)
            local header_size = parse_octal(block:sub(125, 136), "size", path)
            local name = header_text(block:sub(1, 100))
            local prefix = header_text(block:sub(346, 500))
            if prefix ~= "" then name = prefix .. "/" .. name end
            local typeflag = block:sub(157, 157)
            local data_position = position + 512
            local padded = math.ceil(header_size / 512) * 512
            local advance, consumed = padded, 0
            if typeflag == "x" or typeflag == "g" or typeflag == "L" then
                local content = header_size > 0 and reader.read(header_size) or ""
                assert(#content == header_size, "truncated WebDataset tar entry in " .. path)
                consumed = header_size
                if typeflag == "L" then
                    pending_name = header_text(content)
                else
                    local parsed = parse_pax(content, path)
                    if typeflag == "x" then
                        pending_pax = pending_pax or {}
                        for key, value in pairs(parsed) do pending_pax[key] = value end
                    else
                        for key, value in pairs(parsed) do global_pax[key] = value end
                    end
                end
            elseif typeflag == "0" or typeflag == "\0" then
                local overrides = {}
                for key, value in pairs(global_pax) do overrides[key] = value end
                for key, value in pairs(pending_pax or {}) do overrides[key] = value end
                if pending_name ~= nil then overrides.path = pending_name end
                if overrides.path ~= nil then name = overrides.path end
                local entry_size = header_size
                if overrides.size ~= nil then
                    entry_size = assert(tonumber(overrides.size), "invalid WebDataset PAX size in " .. path)
                    assert(entry_size >= 0 and entry_size % 1 == 0,
                        "invalid WebDataset PAX size in " .. path)
                    advance = math.ceil(entry_size / 512) * 512
                end
                local basename = name:match("([^/]+)$")
                assert(basename ~= nil and basename ~= "", "invalid WebDataset tar entry name in " .. path)
                local key, extension = basename:match("^([^%.]+)%.(.+)$")
                if key == nil then key, extension = basename, "data" end
                assert(key ~= "" and extension ~= "" and extension ~= "__key__",
                    "invalid WebDataset field name in " .. path)
                local record = seen[key]
                if record == nil then
                    record = { key = key, fields = {} }
                    seen[key] = record
                    records[#records + 1] = record
                end
                assert(record.fields[extension] == nil, "duplicate WebDataset field: " .. key .. "." .. extension)
                local entry = { shard = path, offset = data_position, size = entry_size, gzip = reader.gzip }
                record.fields[extension] = entry
                samples[#samples + 1] = { key = key, extension = extension, entry = entry }
                pending_pax, pending_name = nil, nil
            else
                assert(typeflag == "5" or typeflag == "1" or typeflag == "2",
                    "unsupported WebDataset tar entry type in " .. path)
                pending_pax, pending_name = nil, nil
            end
            if not reader.skip(advance - consumed) then
                error("truncated WebDataset tar entry in " .. path, 0)
            end
            position = data_position + advance
        end
    end)
    reader.close()
    if not ok then error(issue, 0) end
end

local function brace_expand(pattern)
    local first = pattern:find("{", 1, true)
    if first == nil then
        assert(not pattern:find("}", 1, true), "invalid WebDataset brace pattern: " .. pattern)
        return { pattern }
    end
    local depth, last = 0, nil
    for index = first, #pattern do
        local byte = pattern:sub(index, index)
        if byte == "{" then
            depth = depth + 1
        elseif byte == "}" then
            depth = depth - 1
            if depth == 0 then last = index break end
        end
    end
    assert(last ~= nil, "invalid WebDataset brace pattern: " .. pattern)
    local inside = pattern:sub(first + 1, last - 1)
    assert(inside ~= "", "invalid WebDataset brace pattern: " .. pattern)
    local alternatives = {}
    local range = inside:match("^([+-]?%d+)%.%.([+-]?%d+)$")
    if range ~= nil then
        local start_text, end_text = inside:match("^([+-]?%d+)%.%.([+-]?%d+)$")
        local short_start = start_text:gsub("^[+-]", "")
        local short_end = end_text:gsub("^[+-]", "")
        local start_value, end_value = tonumber(start_text), tonumber(end_text)
        assert(start_value ~= nil and end_value ~= nil and math.abs(start_value) < 2^53
            and math.abs(end_value) < 2^53, "invalid WebDataset brace range: " .. pattern)
        local step = start_value <= end_value and 1 or -1
        local width = 0
        if (#short_start > 1 and short_start:sub(1, 1) == "0")
            or (#short_end > 1 and short_end:sub(1, 1) == "0") then
            width = math.max(#short_start, #short_end)
        end
        assert(math.abs(end_value - start_value) + 1 <= 100000,
            "WebDataset brace range is too large: " .. pattern)
        for value = start_value, end_value, step do
            local text
            if width > 0 then
                local sign = value < 0 and "-" or ""
                text = sign .. string.format("%0" .. (width - #sign) .. "d", math.abs(value))
            else
                text = tostring(value)
            end
            alternatives[#alternatives + 1] = text
        end
    else
        local position = 1
        while true do
            local comma = inside:find(",", position, true)
            local part = comma and inside:sub(position, comma - 1) or inside:sub(position)
            assert(part ~= "", "invalid WebDataset brace pattern: " .. pattern)
            alternatives[#alternatives + 1] = part
            if comma == nil then break end
            position = comma + 1
        end
    end
    local result = {}
    local prefix, suffix = pattern:sub(1, first - 1), pattern:sub(last + 1)
    for _, alternative in ipairs(alternatives) do
        local expanded = brace_expand(prefix .. alternative .. suffix)
        for _, value in ipairs(expanded) do
            result[#result + 1] = value
            assert(#result <= 100000, "WebDataset brace pattern expands too many shards: " .. pattern)
        end
    end
    return result
end

local function content_options(shards, options)
    if type(shards) == "string" then shards = { shards } end
    local count = layout.dense_length(shards, "WebDataset shards", function() return true end)
    assert(count > 0, "WebDataset requires at least one shard path")
    local paths, seen = {}, {}
    for index = 1, count do
        local pattern = shards[index]
        assert(type(pattern) == "string" and pattern ~= "", "WebDataset shards must be nonempty path strings")
        for _, path in ipairs(brace_expand(pattern)) do
            assert(not seen[path], "duplicate WebDataset shard: " .. path)
            seen[path] = true
            paths[#paths + 1] = path
        end
    end
    assert(#paths > 0, "WebDataset requires at least one shard path")
    if options == nil then options = {} end
    assert(type(options) == "table", "WebDataset options must be a table")
    for key in pairs(options) do
        assert(fields[key], "unknown WebDataset option: " .. tostring(key))
    end
    if options.fingerprint ~= nil then
        assert(type(options.fingerprint) == "string" and options.fingerprint ~= "",
            "WebDataset fingerprint must be a nonempty string")
    end
    local selected_fields
    if options.fields ~= nil then
        local count_fields = layout.dense_length(options.fields, "WebDataset fields",
            function(value) return type(value) == "string" end)
        assert(count_fields > 0, "WebDataset fields must select at least one field")
        local seen_fields = {}
        selected_fields = {}
        for index = 1, count_fields do
            local name = options.fields[index]
            assert(type(name) == "string" and name ~= "", "WebDataset fields entries must be nonempty strings")
            assert(not seen_fields[name], "duplicate WebDataset field selection: " .. name)
            seen_fields[name] = true
            selected_fields[index] = name
        end
    end
    return paths, options, selected_fields
end

local function scan(paths)
    local samples, records, seen = {}, {}, {}
    for _, path in ipairs(paths) do scan_shard(path, samples, records, seen) end
    local grouped = {}
    for _, record in ipairs(records) do
        local list = {}
        for extension, entry in pairs(record.fields) do
            list[#list + 1] = { extension = extension, entry = entry }
        end
        table.sort(list, function(left, right) return left.extension < right.extension end)
        grouped[#grouped + 1] = { key = record.key, files = list }
    end
    return grouped
end

local function content_fingerprint(paths, external, fields_prefix)
    if external ~= nil then
        return ("webdataset-v1:shards=%d:%sexternal:%s"):format(#paths, fields_prefix or "", external)
    end
    local index, handle = 1, nil
    local reader = function()
        while true do
            if handle == nil then
                if index > #paths then return nil end
                handle = assert(io.open(paths[index], "rb"), "cannot read WebDataset shard: " .. paths[index])
            end
            local chunk = handle:read(65536)
            if chunk ~= nil and #chunk > 0 then return chunk end
            handle:close()
            handle = nil
            index = index + 1
        end
    end
    return ("webdataset-v1:shards=%d:"):format(#paths) .. (fields_prefix or "") .. identify(reader)
end

local function assert_open(self)
    assert(not self._closed, "WebDataset source is closed")
end

function methods:fingerprint()
    assert_open(self)
    return self._identity
end

function methods:initial_cursor()
    assert_open(self)
    return 0
end

function methods:validate_cursor(cursor)
    assert_open(self)
    assert(type(cursor) == "number" and cursor >= 0 and cursor <= #self._samples
        and cursor % 1 == 0, "invalid WebDataset cursor")
end

function methods:read(cursor)
    assert_open(self)
    assert(type(cursor) == "number" and cursor >= 0 and cursor <= #self._samples
        and cursor % 1 == 0, "invalid WebDataset cursor")
    local record = self._samples[cursor + 1]
    if record == nil then return nil end
    local result = { __key__ = record.key }
    for _, file in ipairs(record.files) do
        local handle = self._handles[file.entry.shard]
        if handle == nil then
            if file.entry.gzip then
                handle = gzip.open(file.entry.shard)
            else
                handle = assert(io.open(file.entry.shard, "rb"), "cannot open WebDataset shard: " .. file.entry.shard)
            end
            self._handles[file.entry.shard] = handle
        end
        local value
        if file.entry.gzip then
            assert(handle:seek(file.entry.offset) == file.entry.offset, "cannot seek WebDataset shard")
            value = file.entry.size > 0 and handle:read(file.entry.size) or ""
        else
            assert(handle:seek("set", file.entry.offset) == file.entry.offset, "cannot seek WebDataset shard")
            value = file.entry.size > 0 and assert(handle:read(file.entry.size)) or ""
        end
        assert(#value == file.entry.size, "truncated WebDataset sample data")
        result[file.extension] = value
    end
    return result, cursor + 1
end

function methods:close()
    if self._closed then return end
    self._closed = true
    for path, handle in pairs(self._handles) do
        handle:close()
        self._handles[path] = nil
    end
end

local function project_fields(samples, selected)
    if selected == nil then return end
    local allowed = {}
    for _, name in ipairs(selected) do allowed[name] = true end
    for _, record in ipairs(samples) do
        local by_extension = {}
        for _, file in ipairs(record.files) do by_extension[file.extension] = file end
        local files = {}
        for _, name in ipairs(selected) do
            assert(by_extension[name] ~= nil,
                "WebDataset sample " .. record.key .. " is missing requested field: " .. name)
        end
        for _, name in ipairs(selected) do files[#files + 1] = by_extension[name] end
        record.files = files
    end
end

return function(shards, options)
    capture.require_eager("creating a WebDataset source")
    replay.reject("creating a WebDataset source")
    local paths, normalized, selected_fields = content_options(shards, options)
    local samples = scan(paths)
    project_fields(samples, selected_fields)
    local fields_prefix = ""
    if selected_fields ~= nil then
        local parts = { ("fields=%.0f:"):format(#selected_fields) }
        for _, name in ipairs(selected_fields) do
            parts[#parts + 1] = ("%d:%s:"):format(#name, name)
        end
        fields_prefix = table.concat(parts)
    end
    local source = setmetatable({
        _samples = samples, _handles = {}, _closed = false,
        _identity = content_fingerprint(paths, normalized.fingerprint, fields_prefix),
    }, metatable)
    return source
end
