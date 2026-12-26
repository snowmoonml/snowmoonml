-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local methods = {}
local options_fields = { batch_size = true, drop_last = true, collate = true, collate_id = true,
    map = true, map_id = true }
local state_fields = { version = true, fingerprint = true, batch_size = true, drop_last = true,
    collate_id = true, map_id = true, cursor = true, position = true, exhausted = true }

local function integer(value)
    return type(value) == "number" and value >= 0 and value < 2^53 and value % 1 == 0
end

local function copy_cursor(value, depth)
    assert(depth <= 29, "stream cursor is nested too deeply or contains a cycle")
    local kind = type(value)
    if kind == "table" then
        assert(not getmetatable(value), "stream cursor requires plain tables")
        local result = {}
        for key, entry in next, value do
            assert(type(key) == "string" or (integer(key) and key > 0), "invalid stream cursor key")
            result[key] = copy_cursor(entry, depth + 1)
        end
        return result
    end
    assert(kind == "string" or kind == "boolean" or (kind == "number" and math.abs(value) < math.huge),
        "stream cursor must contain only finite numbers, strings, booleans, or plain tables")
    return value
end

local function idle(self, action)
    capture.require_eager(action)
    replay.reject(action)
    assert(not self._busy, "stream iterator callback is already running")
end

local function finish(self, ok, ...)
    self._busy = false
    if not ok then error((...), 0) end
    return ...
end

local function invoke(self, callback, ...)
    self._busy = true
    return finish(self, pcall(callback, ...))
end

local function restore_cursor(self, cursor)
    local copy = copy_cursor(cursor, 0)
    if self._validate then self._validate(self._source, copy_cursor(copy, 0)) end
    return copy
end

local function commit_batch(self, cursor, position, exhausted, ...)
    self._cursor, self._position, self._exhausted = cursor, position, exhausted
    return ...
end

local function emit(self, cursor, position, exhausted, first, ...)
    assert(first ~= nil, "stream collate must return a non-nil batch")
    return commit_batch(self, cursor, position, exhausted, first, ...)
end

local function next_batch(self)
    local cursor, batch = copy_cursor(self._cursor, 0), {}
    local exhausted = false
    for slot = 1, self._batch_size do
        local item, next_cursor = self._read(self._source, copy_cursor(cursor, 0))
        if item == nil then
            exhausted = true
            break
        end
        cursor = copy_cursor(next_cursor, 0)
        if self._map then
            item = self._map(item)
            assert(item ~= nil, "stream map must return a non-nil item")
        end
        batch[slot] = item
    end
    local position = self._position + #batch
    assert(integer(position), "stream position exceeds exact integer range")
    if #batch == 0 or (exhausted and self._drop_last) then
        return commit_batch(self, cursor, position, exhausted, nil)
    end
    if self._collate then return emit(self, cursor, position, exhausted, self._collate(batch)) end
    return commit_batch(self, cursor, position, exhausted, batch)
end

function methods:next()
    idle(self, "reading a stream batch")
    if self._exhausted then return nil end
    return invoke(self, next_batch, self)
end

function methods:reset()
    idle(self, "resetting stream iterator")
    self._cursor = restore_cursor(self, self._source:initial_cursor())
    self._position = 0
    self._exhausted = false
    return self
end

function methods:state_dict()
    idle(self, "reading stream iterator state")
    return { version = 1, fingerprint = self._fingerprint, batch_size = self._batch_size,
        drop_last = self._drop_last, collate_id = self._collate_id, map_id = self._map_id,
        cursor = copy_cursor(self._cursor, 0), position = self._position, exhausted = self._exhausted }
end

function methods:prepare_load_state_dict(saved)
    idle(self, "restoring stream iterator state")
    assert(type(saved) == "table" and not getmetatable(saved) and saved.version == 1, "unsupported stream iterator state")
    for key in next, saved do assert(state_fields[key], "unknown stream state field: " .. tostring(key)) end
    assert(saved.map_id == self._map_id, "stream mapping mismatch")
    assert(saved.fingerprint == self._fingerprint, "stream dataset fingerprint mismatch")
    assert(saved.batch_size == self._batch_size and saved.drop_last == self._drop_last
        and saved.collate_id == self._collate_id, "stream batch settings mismatch")
    local position, exhausted = saved.position, saved.exhausted
    assert(integer(position) and type(exhausted) == "boolean"
        and (exhausted or position % self._batch_size == 0), "invalid stream checkpoint position")
    local cursor = invoke(self, restore_cursor, self, saved.cursor)
    return function()
        idle(self, "restoring stream iterator state")
        commit_batch(self, cursor, position, exhausted)
    end
end

function methods:load_state_dict(saved)
    self:prepare_load_state_dict(saved)()
    return self
end

local metatable = { __index = methods, __call = methods.next }

return function(source, options)
    capture.require_eager("creating a stream iterator")
    replay.reject("creating a stream iterator")
    assert(type(source) == "table" and type(source.fingerprint) == "function"
        and type(source.initial_cursor) == "function" and type(source.read) == "function",
        "stream source must implement fingerprint(), initial_cursor(), and read(cursor)")
    assert(source.validate_cursor == nil or type(source.validate_cursor) == "function",
        "stream validate_cursor must be a function")
    if options == nil then options = {} end
    assert(type(options) == "table", "stream options must be a table")
    for key in next, options do assert(options_fields[key], "unknown stream option: " .. tostring(key)) end
    local batch_size = options.batch_size
    if batch_size == nil then batch_size = 1 end
    assert(integer(batch_size) and batch_size > 0, "stream batch size must be a positive integer")
    assert(options.drop_last == nil or type(options.drop_last) == "boolean", "stream drop_last must be a boolean")
    local collate, collate_id = options.collate, options.collate_id
    assert((collate == nil and collate_id == nil) or (type(collate) == "function"
        and type(collate_id) == "string" and collate_id ~= ""), "stream collate requires a nonempty collate_id")
    local map, map_id = options.map, options.map_id
    assert((map == nil and map_id == nil)
        or (type(map) == "function" and type(map_id) == "string" and map_id ~= ""),
        "stream map requires a function and a nonempty map_id")
    local identity = source:fingerprint()
    assert(type(identity) == "string" and identity ~= "", "stream dataset fingerprint must be a nonempty string")
    if map then identity = "stream-map-v1:" .. map_id .. ":" .. identity end
    local self = setmetatable({ _source = source, _read = source.read, _validate = source.validate_cursor,
        _fingerprint = identity, _batch_size = batch_size, _drop_last = options.drop_last == true,
        _collate = collate, _collate_id = collate_id, _map = map, _map_id = map_id,
        _position = 0, _exhausted = false }, metatable)
    self._cursor = restore_cursor(self, source:initial_cursor())
    return self
end
