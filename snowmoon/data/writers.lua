-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local checkpoint_file = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.core.json")
local replay = require("snowmoon.core.replay")

local writers = {}

local function eager(action)
    capture.require_eager(action)
    replay.reject(action)
end

local function dense_array(value, label)
    assert(type(value) == "table", label .. " must be a dense array")
    local count = 0
    for key in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key <= #value and key % 1 == 0,
            label .. " must be a dense array")
        count = count + 1
    end
    assert(count == #value, label .. " must be a dense array")
    return #value
end

local function boolean_option(value, label)
    if value == nil then return false end
    assert(type(value) == "boolean", label .. " must be a boolean")
    return value
end

local function max_depth_option(options, name)
    local max_depth = options.max_depth
    if max_depth == nil then return nil end
    assert(type(max_depth) == "number" and max_depth >= 1 and max_depth < 2^53 and max_depth % 1 == 0,
        name .. " max_depth must be a positive exact integer")
    return max_depth
end

local function output_modes(options, name)
    local overwrite = boolean_option(options.overwrite, name .. " overwrite")
    local append = boolean_option(options.append, name .. " append")
    assert(not (overwrite and append), name .. " overwrite and append cannot be combined")
    return overwrite, append
end

local function read_existing(destination, action)
    if not checkpoint_file.exists(destination) then return nil end
    return checkpoint_file.with_file(destination, "rb", function(file)
        local content, problem = file:read("*a")
        assert(content ~= nil, problem or ("cannot read existing file for " .. action))
        return content
    end)
end

local function output(path, overwrite, append, action, write, check_existing)
    local destination = checkpoint_file.destination(path)
    if append then
        local existing = read_existing(destination, action)
        if check_existing then check_existing(existing) end
        checkpoint_file.atomic_write(destination, function(file)
            if existing and #existing > 0 then assert(file:write(existing)) end
            write(file, existing)
        end, true, true)
        return destination
    end
    if not overwrite then checkpoint_file.require_new(destination) end
    checkpoint_file.atomic_write(destination, write, overwrite, true)
    return destination
end

function writers.json_write(path, value, options)
    eager("writing a JSON file")
    if options == nil then options = {} end
    assert(type(options) == "table", "json_write options must be a table")
    for key in pairs(options) do
        assert(key == "overwrite" or key == "max_depth" or key == "indent",
            "unknown json_write option: " .. tostring(key))
    end
    local overwrite = boolean_option(options.overwrite, "json_write overwrite")
    local max_depth = max_depth_option(options, "json_write")
    local indent = options.indent
    if indent ~= nil then
        assert(type(indent) == "number" and indent >= 0 and indent < 2^53 and indent % 1 == 0,
            "json_write indent must be a non-negative exact integer")
    end
    local encoded = json.encode(value, { max_depth = max_depth or 64, indent = indent }) .. "\n"
    return output(path, overwrite, false, "writing a JSON file", function(file)
        assert(file:write(encoded))
    end)
end

function writers.jsonl_write(path, records, options)
    eager("writing a JSONL file")
    if options == nil then options = {} end
    assert(type(options) == "table", "jsonl_write options must be a table")
    for key in pairs(options) do
        assert(key == "overwrite" or key == "append" or key == "max_depth",
            "unknown jsonl_write option: " .. tostring(key))
    end
    local overwrite, append = output_modes(options, "jsonl_write")
    local max_depth = max_depth_option(options, "jsonl_write")
    local count = dense_array(records, "jsonl_write records")
    local encoded = {}
    for index = 1, count do
        encoded[index] = json.encode(records[index], { max_depth = max_depth or 64 })
    end
    return output(path, overwrite, append, "writing a JSONL file", function(file, existing)
        if count > 0 then
            if existing and #existing > 0 and existing:sub(-1) ~= "\n" then assert(file:write("\n")) end
            for index = 1, count do assert(file:write(encoded[index], "\n")) end
        end
    end)
end

local function csv_cell(value)
    local kind = type(value)
    if kind == "string" then
        assert(not value:find("\0", 1, true), "CSV fields must not contain NUL bytes")
        return value
    elseif kind == "number" then
        assert(value == value and math.abs(value) < math.huge, "CSV numbers must be finite")
        return ("%.17g"):format(value)
    elseif kind == "boolean" then
        return value and "true" or "false"
    end
    error("CSV values must be strings, finite numbers, or booleans", 0)
end

local function csv_char(value, default, label)
    if value == nil then return default end
    assert(type(value) == "string" and #value == 1, label .. " must be a single character")
    local byte = value:byte(1)
    assert(byte ~= 0 and byte ~= 10 and byte ~= 13, label .. " must not be a newline or NUL")
    return value
end

local function csv_pattern(text)
    return (text:gsub("([^%w])", "%%%1"))
end

local function csv_row(row, delimiter, quote, quote_pattern, label)
    local count = dense_array(row, label)
    assert(count > 0, label .. " must not be empty")
    local fields = {}
    for index = 1, count do
        local field = csv_cell(row[index])
        local quoted = field:find(delimiter, 1, true) or field:find(quote, 1, true)
            or field:find("\r", 1, true) or field:find("\n", 1, true)
            or field:match("^%s") or field:match("%s$")
        if quoted then
            field = quote .. field:gsub(quote_pattern, function() return quote .. quote end) .. quote
        end
        fields[index] = field
    end
    return table.concat(fields, delimiter)
end

function writers.lines_write(path, records, options)
    eager("writing a lines file")
    if options == nil then options = {} end
    assert(type(options) == "table", "lines_write options must be a table")
    for key in pairs(options) do
        assert(key == "overwrite" or key == "append", "unknown lines_write option: " .. tostring(key))
    end
    local overwrite, append = output_modes(options, "lines_write")
    local count = dense_array(records, "lines_write records")
    local lines = {}
    for index = 1, count do
        local value = records[index]
        assert(type(value) == "string", "lines_write records must be strings")
        assert(not value:find("\n", 1, true) and not value:find("\r", 1, true),
            "lines_write records must not contain newline characters")
        lines[index] = value
    end
    return output(path, overwrite, append, "writing a lines file", function(file, existing)
        if count > 0 then
            if existing and #existing > 0 and existing:sub(-1) ~= "\n" then assert(file:write("\n")) end
            for index = 1, count do assert(file:write(lines[index], "\n")) end
        end
    end)
end

function writers.bytes_write(path, data, options)
    eager("writing a bytes file")
    assert(type(data) == "string", "bytes_write data must be a string")
    if options == nil then options = {} end
    assert(type(options) == "table", "bytes_write options must be a table")
    for key in pairs(options) do
        assert(key == "overwrite" or key == "append", "unknown bytes_write option: " .. tostring(key))
    end
    local overwrite, append = output_modes(options, "bytes_write")
    return output(path, overwrite, append, "writing a bytes file", function(file)
        if #data > 0 then assert(file:write(data)) end
    end)
end

function writers.csv_write(path, records, options)
    eager("writing a CSV file")
    if options == nil then options = {} end
    assert(type(options) == "table", "csv_write options must be a table")
    for key in pairs(options) do
        assert(key == "overwrite" or key == "append" or key == "delimiter"
            or key == "quote" or key == "header",
            "unknown csv_write option: " .. tostring(key))
    end
    local overwrite, append = output_modes(options, "csv_write")
    local delimiter = csv_char(options.delimiter, ",", "csv_write delimiter")
    local quote = csv_char(options.quote, '"', "csv_write quote")
    assert(delimiter ~= quote, "csv_write delimiter and quote must differ")
    local quote_pattern = csv_pattern(quote)
    local lines = {}
    if options.header ~= nil then
        lines[#lines + 1] = csv_row(options.header, delimiter, quote, quote_pattern, "csv_write header")
    end
    local count = dense_array(records, "csv_write records")
    for index = 1, count do
        lines[#lines + 1] = csv_row(records[index], delimiter, quote, quote_pattern, "csv_write row " .. index)
    end
    return output(path, overwrite, append, "writing a CSV file", function(file, existing)
        if append and existing and #existing > 0 and existing:sub(-1) ~= "\n" and #lines > 0 then
            assert(file:write("\n"))
        end
        for _, line in ipairs(lines) do assert(file:write(line, "\n")) end
    end, function(existing)
        if options.header ~= nil and existing and #existing > 0 then
            error("csv_write header cannot be appended to an existing nonempty file", 0)
        end
    end)
end

function writers.tsv_write(path, records, options)
    eager("writing a TSV file")
    if options == nil then options = {} end
    assert(type(options) == "table", "tsv_write options must be a table")
    for key in pairs(options) do
        if key == "delimiter" then error("tsv_write does not accept delimiter", 0) end
        assert(key == "overwrite" or key == "append" or key == "quote" or key == "header",
            "unknown tsv_write option: " .. tostring(key))
    end
    local copied = {}
    for key, value in pairs(options) do copied[key] = value end
    copied.delimiter = "\t"
    return writers.csv_write(path, records, copied)
end

return writers
