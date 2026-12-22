-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local settings = {}
local max_bytes = 65536

-- Parse the structure directly so only quoted string tokens reach Lua's lexer.
local function parse(source, path)
    local cursor = 1
    local function check(ok, message)
        assert(ok, ("%s at byte %d: %s"):format(path, cursor, message))
    end
    local function match(pattern)
        local first, last = source:find("^" .. pattern, cursor)
        if first then
            cursor = last + 1
            return source:sub(first, last)
        end
    end
    local function skip()
        repeat match("%s*") until not match("%-%-[^\n]*")
    end
    local function consume(token)
        skip()
        if source:sub(cursor, cursor + #token - 1) ~= token then return false end
        cursor = cursor + #token
        return true
    end
    local function expect(token)
        check(consume(token), "expected " .. token)
    end
    local function string_value()
        skip()
        local start, quote = cursor, source:sub(cursor, cursor)
        check(quote == '"' or quote == "'", "expected a string literal")
        cursor = cursor + 1
        while cursor <= #source do
            local character = source:sub(cursor, cursor)
            cursor = cursor + 1
            if character == quote then
                -- The lexer has isolated a single quoted token.
                local literal, err = load("return " .. source:sub(start, cursor - 1), "@" .. path, "t", {})
                check(literal, err or "invalid string literal")
                return literal()
            end
            if character == "\\" then cursor = cursor + 1 end
        end
        check(false, "unterminated string literal")
    end
    local value
    local function table_value(depth)
        check(depth <= 16, "tables nested too deeply")
        local result, form = {}, nil
        while not consume("}") do
            local start, key = cursor, nil
            if consume("[") then
                key = string_value()
                expect("]")
                expect("=")
            else
                key = match("[%a_][%w_]*")
                if not key or not consume("=") then cursor, key = start, nil end
            end
            local entry = key and "record" or "list"
            check(not form or form == entry, "mixed fields and list entries")
            form = entry
            if key then check(result[key] == nil, "duplicate field " .. key) end
            result[key or (#result + 1)] = value(depth)
            if not consume(",") then
                expect("}")
                break
            end
        end
        return result
    end
    value = function(depth)
        skip()
        local character = source:sub(cursor, cursor)
        if character == '"' or character == "'" then return string_value() end
        if consume("{") then return table_value(depth + 1) end
        local word = match("[%a_][%w_]*")
        if word == "true" then return true end
        if word == "false" then return false end
        check(not word, "expected a literal value")
        local mantissa = match("%-?%d+%.?%d*") or match("%-?%.%d+")
        local number = mantissa and tonumber(mantissa .. (match("[eE][+-]?%d+") or ""))
        check(number and math.abs(number) < math.huge, "expected a literal value")
        return number
    end
    skip()
    check(match("[%a_][%w_]*") == "return", "expected a returned table")
    expect("{")
    local result = table_value(1)
    skip()
    check(cursor > #source, "unexpected text after the table")
    return result
end

function settings.decode(source, path)
    assert(#source <= max_bytes, "settings file exceeds 64 KiB")
    local values = parse(source, path)
    assert(values.format == 1, "unsupported settings format in " .. path .. " (expected format = 1)")
    return values
end

function settings.read(path)
    local file = assert(io.open(path, "rb"))
    local source = file:read(max_bytes + 1) or ""
    assert(file:close())
    return settings.decode(source, path)
end

local function quote(value)
    return '"' .. value:gsub('[%z\1-\31\127"\\]', function(character)
        if character == '"' or character == "\\" then return "\\" .. character end
        return ("\\%03d"):format(character:byte())
    end) .. '"'
end

local function encode(value, depth)
    local kind = type(value)
    if kind == "string" then return quote(value) end
    if kind == "boolean" then return tostring(value) end
    if kind == "number" then
        assert(math.abs(value) < math.huge, "settings number must be finite")
        return ("%.17g"):format(value)
    end
    assert(kind == "table" and depth <= 16, "expected a settings literal within 16 table levels")
    local keys = {}
    local list = #value > 0
    for key in pairs(value) do
        assert((list and type(key) == "number" and key % 1 == 0 and key >= 1 and key <= #value)
            or (not list and type(key) == "string"), "expected a record or a dense list")
        keys[#keys + 1] = key
    end
    assert(not list or #keys == #value, "expected a dense list")
    table.sort(keys)
    local lines = {}
    for index, key in ipairs(keys) do
        local field = list and "" or ("[" .. quote(key) .. "] = ")
        lines[index] = string.rep("    ", depth) .. field .. encode(value[key], depth + 1) .. ",\n"
    end
    return "{\n" .. table.concat(lines) .. string.rep("    ", depth - 1) .. "}"
end

function settings.encode(values)
    assert(values.format == 1, "expected settings format 1")
    local source = "return " .. encode(values, 1) .. "\n"
    assert(#source <= max_bytes, "settings file exceeds 64 KiB")
    return source
end

function settings.export(checkpoint, source, replace)
    require("examples.training_checkpoint").atomic_write(checkpoint .. ".settings.lua", function(file)
        assert(file:write(source))
    end, replace, true)
end

function settings.write(checkpoint, values, replace)
    settings.export(checkpoint, settings.encode(values), replace)
end

local metadata = {
    snowmoon = true, luajit = true, gpu = true, ["compute-capability"] = true, ["cuda-driver-api"] = true,
    nvrtc = true, ["nvrtc-target"] = true, ["completed-update"] = true, overrides = true,
    ["data-fingerprint"] = true, ["data-base"] = true, format = true, compatibility = true,
    runtime_segments = true, sources = true,
}

function settings.merge(path, options, names, fixed, embedded)
    local overrides = {}
    for key in pairs(options) do
        if key ~= "config" then overrides[#overrides + 1] = key end
    end
    table.sort(overrides)
    local saved = embedded or (path and settings.read(path))
    if not saved then return overrides end
    local known = {}
    for _, key in ipairs(names) do known[key] = true end
    for key, value in pairs(saved) do
        if known[key] then
            assert(type(value) == "string" or type(value) == "number", "invalid config value for " .. key)
            if options[key] == nil then options[key] = value end
        elseif fixed[key] ~= nil then
            assert(fixed[key] == value, "config does not match this recipe's " .. key)
        else
            assert(metadata[key], "unknown config field " .. key)
        end
    end
    return overrides, saved
end

local function describe(value)
    if value == nil then return "missing" end
    if type(value) == "table" then return "table" end
    return tostring(value)
end

-- Compare parsed values so formatting and comments have no effect.
function settings.differences(saved, current)
    local differences = {}
    local function compare(old, new, field)
        if type(old) == "table" and type(new) == "table" then
            local keys, seen = {}, {}
            for _, values in ipairs({ old, new }) do
                for key in pairs(values) do
                    if not seen[key] then keys[#keys + 1], seen[key] = key, true end
                end
            end
            table.sort(keys, function(a, b) return tostring(a) < tostring(b) end)
            for _, key in ipairs(keys) do
                local name = field == "" and tostring(key) or field .. "." .. tostring(key)
                compare(old[key], new[key], name)
            end
        elseif old ~= new then
            differences[#differences + 1] = { field = field, old = old, new = new }
        end
    end
    compare(saved, current, "")
    return differences
end

function settings.require_matching(embedded, explicit)
    local lines = {}
    for _, diff in ipairs(settings.differences(embedded, explicit)) do
        lines[#lines + 1] = ("%s: checkpoint %s, config %s"):format(diff.field, describe(diff.old), describe(diff.new))
    end
    assert(#lines == 0, "config differs from the checkpoint; omit --config and use flags for intentional overrides:\n  "
        .. table.concat(lines, "\n  "))
end

function settings.report(saved, values, environment, overrides)
    if not saved then return end
    local segments = saved.runtime_segments
    if segments and #segments > 0 then
        for _, diff in ipairs(settings.differences(segments[#segments].environment, environment)) do
            io.stderr:write(("Settings environment differs for %s: saved %s, current %s\n")
                :format(diff.field, describe(diff.old), describe(diff.new)))
        end
    else
        for _, key in ipairs({ "snowmoon", "luajit", "gpu", "compute-capability", "cuda-driver-api", "nvrtc", "nvrtc-target" }) do
            if saved[key] ~= nil and saved[key] ~= environment[key] then
                io.stderr:write(("Settings environment differs for %s: saved %s, current %s\n")
                    :format(key, describe(saved[key]), describe(environment[key])))
            end
        end
    end
    for _, key in ipairs(overrides) do
        if saved[key] ~= nil and tostring(saved[key]) ~= tostring(values[key]) then
            io.stderr:write(("Settings override --%s: %s -> %s\n"):format(key, tostring(saved[key]), tostring(values[key])))
        end
    end
end

local function command_output(command)
    local process = io.popen(command, "r")
    if not process then return nil end
    local value = process:read("*a")
    if not process:close() then return nil end
    return value and (value:gsub("\n$", ""))
end

function settings.environment(cuda)
    local values = { snowmoon = require("snowmoon.version"), luajit = jit.version, gc64 = require("ffi").abi("gc64"),
        os = jit.os, arch = jit.arch, ["openblas-threads"] = os.getenv("OPENBLAS_NUM_THREADS"),
        ["omp-threads"] = os.getenv("OMP_NUM_THREADS") }
    local module = package.searchpath("snowmoon", package.path)
    local directory = module and module:match("^(.*)/snowmoon%.lua$")
    if directory then
        local marker = io.open(directory .. "/.git", "rb")
        if marker then
            marker:close()
            local git = "git --no-optional-locks -C '" .. directory:gsub("'", "'\\''") .. "' "
            local revision = command_output(git .. "rev-parse --verify HEAD 2>/dev/null")
            values.commit = revision and revision:match("^%x+$")
            if values.commit then
                local status = command_output(git .. "status --porcelain 2>/dev/null")
                if status then values.dirty = status ~= "" end
                if values.dirty then
                    values["tracked-diff-git-object"] = command_output(git .. "diff --binary --no-ext-diff --no-textconv HEAD 2>/dev/null | "
                        .. git .. "hash-object --stdin 2>/dev/null")
                end
            end
        end
    end
    if cuda then
        local info = require("snowmoon.backend.cuda.runtime").describe(cuda)
        values.gpu, values["compute-capability"] = info.gpu, info.capability
        values["cuda-driver-api"], values["cuda-runtime"], values.nvrtc = info.driver, info.runtime, info.nvrtc
        values["nvrtc-target"] = ("compute_%d"):format(require("snowmoon.backend.cuda.compiler").target(cuda.nvrtc, cuda.capability))
    end
    return values
end

return settings
