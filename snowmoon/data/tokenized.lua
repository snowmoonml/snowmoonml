-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local methods = {}
local fields = { tokenizer = true, max_length = true, dtype = true, bos_id = true, eos_id = true,
    skip_long = true, truncation_side = true, skip_empty = true, add_special_tokens = true }
local cursor_fields = { version = true, source = true }
local metatable = { __index = methods }

local function integer(value, label, minimum)
    assert(type(value) == "number" and value >= minimum and value < 2^53 and value % 1 == 0,
        "tokenized source " .. label .. " must be an exact integer >= " .. minimum)
    return value
end

local function copy_value(value, depth)
    assert(depth <= 29, "tokenized source cursor is nested too deeply or contains a cycle")
    local kind = type(value)
    if kind == "table" then
        assert(not getmetatable(value), "tokenized source cursor requires plain tables")
        local result = {}
        for key, entry in next, value do
            assert(type(key) == "string" or (type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0),
                "invalid tokenized source cursor key")
            result[key] = copy_value(entry, depth + 1)
        end
        return result
    end
    assert(kind == "string" or kind == "boolean" or (kind == "number" and math.abs(value) < math.huge),
        "tokenized source cursor must contain only finite numbers, strings, booleans, or plain tables")
    return value
end

local function tokenizer_fingerprint(tokenizer)
    local state = tokenizer:state_dict()
    assert(type(state) == "table" and not getmetatable(state),
        "tokenized source tokenizer state_dict must return a plain table")
    local a, b, length = 0, 0, 0
    local function feed(text)
        length = length + #text
        for index = 1, #text do
            local byte = text:byte(index)
            a = (a * 257 + byte) % 2147483647
            b = (b * 65599 + byte) % 2147483629
        end
    end
    local function visit(value, depth)
        assert(depth <= 29, "tokenized source tokenizer state is nested too deeply")
        local kind = type(value)
        if kind == "string" then
            feed("s" .. #value .. ":")
            feed(value)
        elseif kind == "number" then
            assert(value == value and math.abs(value) < math.huge,
                "tokenized source tokenizer state contains a non-finite number")
            feed("n" .. string.format("%.17g", value) .. ";")
        elseif kind == "boolean" then
            feed(value and "t" or "f")
        elseif kind == "table" then
            assert(not getmetatable(value), "tokenized source tokenizer state requires plain tables")
            local keys = {}
            for key in pairs(value) do
                assert(type(key) == "string" or (type(key) == "number" and math.abs(key) < math.huge),
                    "invalid tokenized source tokenizer state key")
                keys[#keys + 1] = key
            end
            table.sort(keys, function(left, right)
                local lt, rt = type(left), type(right)
                if lt ~= rt then return lt < rt end
                if lt == "number" then return left < right end
                return left < right
            end)
            feed("t" .. #keys .. "{")
            for _, key in ipairs(keys) do
                feed(type(key) == "number" and "k" or "K")
                visit(key, depth + 1)
                visit(value[key], depth + 1)
                feed(";")
            end
            feed("}")
        else
            error("tokenized source tokenizer state contains unsupported " .. kind, 0)
        end
    end
    visit(state, 0)
    return ("%d-%d-%d"):format(length, a, b)
end

local function assert_open(self)
    assert(not self._closed, "tokenized source is closed")
end

local function validate_cursor(self, cursor)
    assert(type(cursor) == "table" and not getmetatable(cursor), "invalid tokenized source cursor")
    for key in pairs(cursor) do
        assert(cursor_fields[key], "unknown tokenized source cursor field: " .. tostring(key))
    end
    assert(cursor.version == 1, "unsupported tokenized source cursor version")
    copy_value(cursor.source, 0)
    if type(self._source.validate_cursor) == "function" then
        self._source:validate_cursor(copy_value(cursor.source, 0))
    end
end

function methods:fingerprint()
    assert_open(self)
    return self._identity
end

function methods:initial_cursor()
    assert_open(self)
    return { version = 1, source = copy_value(self._source:initial_cursor(), 0) }
end

function methods:validate_cursor(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
end

function methods:read(cursor)
    assert_open(self)
    validate_cursor(self, cursor)
    local source_cursor = copy_value(cursor.source, 0)
    while true do
        local record, next_cursor = self._source:read(copy_value(source_cursor, 0))
        if record == nil then return nil end
        assert(type(record) == "string", "tokenized source expects string records")
        local encoded = self._tokenizer:encode(record,
            { add_special_tokens = self._add_special_tokens })
        assert(type(encoded) == "table", "tokenized source tokenizer encode must return an array")
        for index = 1, #encoded do
            local value = encoded[index]
            assert(type(value) == "number" and value == value
                and math.abs(value) < math.huge and value % 1 == 0,
                "tokenized source tokenizer encode must return integer token IDs")
        end
        local total = #encoded + (self._bos_id and 1 or 0) + (self._eos_id and 1 or 0)
        if (self._skip_long and self._max_length and total > self._max_length)
            or (self._skip_empty and total == 0) then
            source_cursor = copy_value(next_cursor, 0)
        else
            local pending, slot = {}, 0
            local function append(value)
                slot = slot + 1
                pending[slot] = value
            end
            if self._bos_id then append(self._bos_id) end
            for index = 1, #encoded do append(encoded[index]) end
            if self._eos_id then append(self._eos_id) end
            local first = 1
            if self._max_length and total > self._max_length then
                if self._truncation_side == "left" then first = total - self._max_length + 1 end
                slot = self._max_length
            end
            local ids = {}
            for index = 1, slot do ids[index] = pending[first + index - 1] end
            local result = tensor.new_indices(ids, { slot }, { dtype = self._dtype })
            return result, { version = 1, source = next_cursor }
        end
    end
end

function methods:close()
    if self._closed then return end
    self._closed = true
    if type(self._source.close) == "function" then self._source:close() end
end

return function(source, options)
    capture.require_eager("opening a tokenized source")
    replay.reject("opening a tokenized source")
    assert(type(source) == "table" and type(source.fingerprint) == "function"
        and type(source.initial_cursor) == "function" and type(source.read) == "function",
        "tokenized source must implement fingerprint(), initial_cursor(), and read(cursor)")
    assert(type(options) == "table", "tokenized source options must be a table")
    for key in next, options do
        assert(fields[key], "unknown tokenized source option: " .. tostring(key))
    end
    local tokenizer = options.tokenizer
    assert(type(tokenizer) == "table" and type(tokenizer.encode) == "function"
        and type(tokenizer.state_dict) == "function",
        "tokenized source tokenizer must implement encode() and state_dict()")
    local max_length = options.max_length
    if max_length ~= nil then max_length = integer(max_length, "max_length", 1) end
    local bos_id, eos_id = options.bos_id, options.eos_id
    if bos_id ~= nil then bos_id = integer(bos_id, "bos_id", 0) end
    if eos_id ~= nil then eos_id = integer(eos_id, "eos_id", 0) end
    assert(options.skip_long == nil or type(options.skip_long) == "boolean",
        "tokenized source skip_long must be a boolean")
    local skip_long = options.skip_long == true
    assert(not skip_long or max_length ~= nil, "tokenized source skip_long requires max_length")
    local truncation_side = options.truncation_side or "right"
    assert(truncation_side == "right" or truncation_side == "left",
        "tokenized source truncation_side must be 'right' or 'left'")
    assert(options.skip_empty == nil or type(options.skip_empty) == "boolean",
        "tokenized source skip_empty must be a boolean")
    local skip_empty = options.skip_empty == true
    assert(options.add_special_tokens == nil or type(options.add_special_tokens) == "boolean",
        "tokenized source add_special_tokens must be a boolean")
    local add_special_tokens = options.add_special_tokens ~= false
    local format = options.dtype or "int64"
    assert(format == "int32" or format == "int64", "tokenized source dtype must be int32 or int64")
    local identity = source:fingerprint()
    assert(type(identity) == "string" and identity ~= "", "tokenized source fingerprint must be a nonempty string")
    local tokenizer_id = tokenizer_fingerprint(tokenizer)
    local length_label = max_length == nil and "all" or tostring(max_length)
    return setmetatable({
        _source = source, _tokenizer = tokenizer, _max_length = max_length, _dtype = format,
        _bos_id = bos_id, _eos_id = eos_id, _skip_long = skip_long,
        _truncation_side = truncation_side, _skip_empty = skip_empty,
        _add_special_tokens = add_special_tokens,
        _identity = "tokenized-v1:max_length=" .. length_label .. ":dtype=" .. format
            .. ":bos=" .. (bos_id == nil and "none" or tostring(bos_id))
            .. ":eos=" .. (eos_id == nil and "none" or tostring(eos_id))
            .. (skip_long and ":skip_long=1" or "")
            .. (truncation_side == "left" and ":truncation_side=left" or "")
            .. (skip_empty and ":skip_empty=1" or "")
            .. (not add_special_tokens and ":add_special_tokens=0" or "")
            .. ":tokenizer=" .. tokenizer_id .. ":" .. identity,
        _closed = false,
    }, metatable)
end
