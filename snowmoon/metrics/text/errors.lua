-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local methods = {}

local function check_segments(hypotheses, references, name)
    assert(type(hypotheses) == "table" and type(references) == "table",
        name .. " expects dense arrays of hypothesis and reference strings")
    local count = #hypotheses
    assert(#references == count, name .. " requires matching numbers of hypotheses and references")
    for key in pairs(hypotheses) do
        assert(type(key) == "number" and key >= 1 and key <= count and key % 1 == 0,
            name .. " hypotheses must be a dense array")
    end
    for key in pairs(references) do
        assert(type(key) == "number" and key >= 1 and key <= count and key % 1 == 0,
            name .. " references must be a dense array")
    end
    for index = 1, count do
        assert(type(hypotheses[index]) == "string" and type(references[index]) == "string",
            name .. " entries must be strings")
    end
    return count
end

local function normalize(text, settings)
    if settings._strip then text = text:gsub("^%s+", ""):gsub("%s+$", "") end
    if settings._collapse then text = text:gsub("%s+", " ") end
    return settings._lowercase and text:lower() or text
end

local function new_metric(kind, options)
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "lowercase" or key == "strip" or key == "collapse_whitespace",
            "unknown metric option: " .. tostring(key))
    end
    local lowercase, strip, collapse = options.lowercase, options.strip, options.collapse_whitespace
    if lowercase == nil then lowercase = false end
    if strip == nil then strip = false end
    if collapse == nil then collapse = false end
    assert(type(lowercase) == "boolean", kind .. " lowercase must be a boolean")
    assert(type(strip) == "boolean", kind .. " strip must be a boolean")
    assert(type(collapse) == "boolean", kind .. " collapse_whitespace must be a boolean")
    return setmetatable({ _lowercase = lowercase, _strip = strip, _collapse = collapse,
        _errors = 0, _count = 0, _kind = kind }, { __index = methods })
end

local function utf8_characters(text)
    local result = {}
    local index = 1
    while index <= #text do
        local byte = text:byte(index)
        local length = 1
        if byte >= 0xC2 and byte <= 0xDF then length = 2
        elseif byte >= 0xE0 and byte <= 0xEF then length = 3
        elseif byte >= 0xF0 and byte <= 0xF4 then length = 4 end
        if index + length - 1 > #text then length = 1 end
        result[#result + 1] = text:sub(index, index + length - 1)
        index = index + length
    end
    return result
end

local function token_errors(expected, actual)
    local previous, current = { [0] = 0 }, {}
    for column = 1, #actual do previous[column] = column end
    for row, character in ipairs(expected) do
        current[0] = row
        for column, candidate in ipairs(actual) do
            local substitution = character == candidate and 0 or 1
            current[column] = math.min(previous[column] + 1, current[column - 1] + 1,
                previous[column - 1] + substitution)
        end
        previous, current = current, previous
    end
    return previous[#actual], #expected
end

local function word_tokens(text)
    local result = {}
    for word in text:gmatch("%S+") do result[#result + 1] = word end
    return result
end

local function character_errors(reference, hypothesis)
    return token_errors(utf8_characters(reference), utf8_characters(hypothesis))
end

local function word_error_errors(reference, hypothesis)
    return token_errors(word_tokens(reference), word_tokens(hypothesis))
end

function methods:update(hypotheses, references)
    capture.require_eager("updating a metric")
    replay.reject("updating a metric")
    local count = check_segments(hypotheses, references, self._kind)
    local errors, reference_units = 0, 0
    if self._kind == "exact_match" then
        for index = 1, count do
            if normalize(hypotheses[index], self) == normalize(references[index], self) then
                errors = errors + 1
            end
        end
        reference_units = count
    else
        for index = 1, count do
            local reference = normalize(references[index], self)
            local hypothesis = normalize(hypotheses[index], self)
            local edits, units
            if self._kind == "word_error_rate" then
                edits, units = word_error_errors(reference, hypothesis)
            else
                edits, units = character_errors(reference, hypothesis)
            end
            errors = errors + edits
            reference_units = reference_units + units
        end
    end
    assert(reference_units < 2^53 and self._count + reference_units < 2^53,
        "metric count exceeds Lua's exact integer range")
    self._errors = self._errors + errors
    self._count = self._count + reference_units
    return self
end

function methods:compute()
    if self._kind == "exact_match" then
        if self._count == 0 then return 0 end
        return self._errors / self._count
    end
    if self._count == 0 then return self._errors == 0 and 0 or math.huge end
    return self._errors / self._count
end

function methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    self._errors, self._count = 0, 0
    return self
end

return {
    exact_match = function(options) return new_metric("exact_match", options) end,
    word_error_rate = function(options) return new_metric("word_error_rate", options) end,
    character_error_rate = function(options) return new_metric("character_error_rate", options) end,
}
