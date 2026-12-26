-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local random = require("snowmoon.core.random")
local replay = require("snowmoon.core.replay")

local methods = {}
local fields = { version = true, algorithm = true, fingerprint = true, size = true,
    batch_size = true, drop_last = true, seed = true, position = true }

local function is_integer(value)
    return type(value) == "number" and value >= 0 and value < 2^53 and value % 1 == 0
end

local function require_idle(self, operation)
    capture.require_eager(operation)
    replay.reject(operation)
    assert(not self._reading, "batch reader is already running")
end

local function finish_batch(self, position, ok, ...)
    self._reading = false
    if not ok then error((...), 0) end
    assert((...) ~= nil, "get_batch must return a non-nil batch")
    self._position = position
    return ...
end

function methods:next()
    require_idle(self, "reading a batch")
    local position = self._position
    local count = math.min(self._batch_size, self._limit - position)
    if count == 0 then return nil end
    local indices, order = {}, self._order
    for slot = 1, count do
        local index = position + slot
        indices[slot] = order and order[index] or index
    end
    self._reading = true
    return finish_batch(self, position + count, pcall(self._read_batch, self._source, indices))
end

local function fingerprint(source)
    assert(type(source.fingerprint) == "function", "dataset fingerprint must be a nonempty string returned by fingerprint()")
    local identity = source:fingerprint()
    assert(type(identity) == "string" and identity ~= "", "dataset fingerprint must be a nonempty string")
    return identity
end

function methods:reset()
    require_idle(self, "resetting batch iterator")
    self._position = 0
    return self
end

function methods:state_dict()
    require_idle(self, "reading batch iterator state")
    return { version = 1, algorithm = self._algorithm, fingerprint = fingerprint(self._source),
        size = self._size, batch_size = self._batch_size, drop_last = self._drop_last, seed = self._seed,
        position = self._position }
end

function methods:prepare_load_state_dict(saved)
    require_idle(self, "restoring batch iterator state")
    assert(type(saved) == "table" and not getmetatable(saved) and saved.version == 1,
        "unsupported batch iterator state")
    for key in next, saved do assert(fields[key], "unknown batch state field: " .. tostring(key)) end
    assert(saved.algorithm == self._algorithm and saved.size == self._size and saved.batch_size == self._batch_size
        and saved.drop_last == self._drop_last and saved.seed == self._seed, "batch settings mismatch")
    assert(saved.fingerprint == fingerprint(self._source), "dataset fingerprint mismatch")
    local position = saved.position
    assert(is_integer(position) and position <= self._limit
        and (position == self._limit or position % self._batch_size == 0), "invalid batch checkpoint position")
    return function()
        require_idle(self, "restoring batch iterator state")
        self._position = position
    end
end

function methods:load_state_dict(saved)
    self:prepare_load_state_dict(saved)()
    return self
end

local metatable = { __index = methods, __call = methods.next }

local function shuffled_order(size, seed)
    local draw, order = random(seed), {}
    for position = 1, size do order[position] = position end
    for position = size, 2, -1 do
        local other = math.floor(draw() * position) + 1
        order[position], order[other] = order[other], order[position]
    end
    return order
end

return function(source, options)
    capture.require_eager("creating a batch iterator")
    replay.reject("creating a batch iterator")
    assert(type(source) == "table" and is_integer(source.size), "dataset size must be a non-negative integer")
    assert(type(source.get_batch) == "function", "dataset must implement get_batch(indices)")
    if options == nil then options = {} end
    assert(type(options) == "table", "batch options must be a table")
    for key in next, options do
        assert(key == "batch_size" or key == "seed" or key == "drop_last", "unknown batch option: " .. tostring(key))
    end
    local size, batch_size, seed, drop_last = source.size, options.batch_size, options.seed, options.drop_last
    if batch_size == nil then batch_size = 1 end
    assert(is_integer(batch_size) and batch_size > 0, "batch size must be a positive integer")
    assert(drop_last == nil or type(drop_last) == "boolean", "drop_last must be a boolean")
    return setmetatable({
        _source = source, _read_batch = source.get_batch, _size = size,
        _batch_size = batch_size, _drop_last = drop_last == true, _seed = seed,
        _algorithm = seed == nil and "sequential-v1" or "park-miller-shuffle-v1",
        _order = seed ~= nil and shuffled_order(size, seed) or nil,
        _position = 0, _limit = drop_last and size - size % batch_size or size,
    }, metatable)
end
