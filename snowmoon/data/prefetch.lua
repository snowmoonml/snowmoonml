-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local process = require("snowmoon.core.process")
local replay = require("snowmoon.core.replay")
local worker = require("snowmoon.data.worker")

local methods = {}
local fields = { map = true, map_id = true, workers = true, runner = true, timeout_ms = true,
    max_batch_bytes = true }
local state_fields = { version = true, map = true, map_id = true, source = true, finished = true }
local entrypoint = [[
package.path, package.cpath = arg[1], arg[2]
require("snowmoon.data.worker").run(arg[3], tonumber(arg[4]), tonumber(arg[5]))
]]

local function valid_string(value)
    return type(value) == "string" and value ~= "" and not value:find("\0", 1, true)
end

local function integer(value, minimum, maximum, name)
    assert(type(value) == "number" and value >= minimum and value <= maximum and value % 1 == 0,
        name .. " must be an integer in [" .. minimum .. ", " .. maximum .. "]")
    return value
end

local function copy_state(value, depth)
    assert(depth <= 29, "prefetch source state is nested too deeply or contains a cycle")
    if type(value) ~= "table" then
        local kind = type(value)
        assert(kind == "string" or kind == "boolean" or (kind == "number" and math.abs(value) < math.huge),
            "prefetch source state must be plain checkpoint data")
        return value
    end
    assert(not getmetatable(value), "prefetch source state requires plain tables")
    local copy = {}
    for key, item in next, value do
        local valid_index = type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0
        assert(type(key) == "string" or valid_index, "invalid prefetch source state key")
        copy[key] = copy_state(item, depth + 1)
    end
    return copy
end

local function idle(self, operation)
    capture.require_eager(operation)
    replay.reject(operation)
    assert(not self._closed, "prefetch loader is closed")
    assert(not self._busy, "prefetch loader is already running")
end

local function snapshot(loader)
    local state = loader:state_dict()
    assert(type(state) == "table", "prefetch source state_dict must return a table")
    return copy_state(state, 0)
end

local function stop(self)
    for _, owner in ipairs(self._pool) do process.close(owner) end
    self._pool, self._pending, self._end_queued = {}, {}, false
end

local function dispatch(self, owner)
    local batch = worker.pack(self._loader:next())
    local state = snapshot(self._loader)
    if batch[1] == nil then return { eof = true, state = state } end
    if not owner then
        owner = process.start(self._runner, { "-E", "-e", entrypoint, "--", "/dev/null",
            package.path, package.cpath, self._map, tostring(self._limit) })
        self._pool[#self._pool + 1] = owner
    end
    worker.submit(owner[0], batch, self._limit, self._timeout)
    return { owner = owner, state = state }
end

local function enqueue(self, owner)
    if self._end_queued then return end
    local ok, entry = pcall(dispatch, self, owner)
    if not ok then entry = { error = tostring(entry) } end
    self._pending[#self._pending + 1] = entry
    self._end_queued = entry.eof or entry.error ~= nil
end

local function next_batch(self)
    if self._finished then return nil end
    if #self._pending == 0 then
        for _ = 1, self._workers do
            enqueue(self)
            if self._end_queued then break end
        end
    end
    local entry = table.remove(self._pending, 1)
    if entry.error then error(entry.error, 0) end
    if entry.eof then
        self._state, self._finished = entry.state, true
        stop(self)
        return nil
    end
    local result = worker.collect(entry.owner[0], self._limit, self._timeout)
    self._state = entry.state
    enqueue(self, entry.owner)
    return unpack(result, 1, result.n)
end

function methods:reset()
    idle(self, "resetting prefetch loader")
    stop(self)
    local commit = self._loader:prepare_load_state_dict(copy_state(self._initial, 0))
    assert(type(commit) == "function", "prefetch source must prepare a restore function")
    commit()
    self._state, self._finished = copy_state(self._initial, 0), false
    return self
end

function methods:next()
    idle(self, "reading a prefetched batch")
    self._busy = true
    local result = worker.pack(pcall(next_batch, self))
    if not result[1] then
        stop(self)
        local ok, problem = pcall(function()
            self._loader:prepare_load_state_dict(copy_state(self._state, 0))()
        end)
        self._busy = false
        if not ok then
            self._closed = true
            error(tostring(result[2]) .. "\nprefetch could not restore its source: " .. tostring(problem), 0)
        end
        error(result[2], 0)
    end
    self._busy = false
    return unpack(result, 2, result.n)
end

function methods:state_dict()
    idle(self, "reading prefetch state")
    return { version = 1, map = self._map, map_id = self._map_id,
        source = copy_state(self._state, 0), finished = self._finished }
end

function methods:prepare_load_state_dict(saved)
    idle(self, "restoring prefetch state")
    assert(type(saved) == "table" and not getmetatable(saved) and saved.version == 1
        and type(saved.finished) == "boolean", "invalid prefetch state")
    for key in next, saved do assert(state_fields[key], "unknown prefetch state field: " .. tostring(key)) end
    assert(saved.map == self._map and saved.map_id == self._map_id, "prefetch mapping settings mismatch")
    local state, finished = copy_state(saved.source, 0), saved.finished
    local commit = self._loader:prepare_load_state_dict(copy_state(state, 0))
    assert(type(commit) == "function", "prefetch source must prepare a restore function")
    return function()
        idle(self, "restoring prefetch state")
        stop(self)
        commit()
        self._state, self._finished = state, finished
    end
end

function methods:load_state_dict(saved)
    self:prepare_load_state_dict(saved)()
    return self
end

function methods:close()
    if self._closed then return end
    idle(self, "closing a prefetch loader")
    stop(self)
    self._closed = true
end

local metatable = { __index = methods, __call = methods.next }

local function current_runner()
    if type(arg) == "table" then
        local index = 0
        while arg[index - 1] do index = index - 1 end
        if index < 0 then return arg[index] end
    end
    return "luajit"
end

return function(loader, options)
    capture.require_eager("creating a prefetch loader")
    replay.reject("creating a prefetch loader")
    assert(type(loader) == "table" and type(loader.next) == "function" and type(loader.state_dict) == "function"
        and type(loader.prepare_load_state_dict) == "function", "prefetch requires a checkpointable loader")
    assert(type(options) == "table", "prefetch options must be a table")
    for key in next, options do assert(fields[key], "unknown prefetch option: " .. tostring(key)) end
    assert(valid_string(options.map), "prefetch map must name a Lua module")
    local map_id = options.map_id
    if map_id == nil then map_id = options.map end
    assert(valid_string(map_id), "prefetch map_id must be a nonempty string")
    local workers = options.workers
    if workers == nil then workers = 1 end
    local limit = options.max_batch_bytes
    if limit == nil then limit = 64 * 1024 * 1024 end
    local timeout = options.timeout_ms
    if timeout ~= nil then integer(timeout, 1, 2^31 - 1, "prefetch timeout_ms") end
    local runner = options.runner
    if runner == nil then runner = os.getenv("SNOWMOON_LUAJIT") or current_runner() end
    assert(valid_string(runner), "prefetch runner must be a LuaJIT executable path")
    local initial = snapshot(loader)
    return setmetatable({ _loader = loader, _map = options.map, _map_id = map_id, _runner = runner,
        _workers = integer(workers, 1, 2^31 - 1, "prefetch workers"),
        _limit = integer(limit, 1024, 2^31 - 1, "prefetch max_batch_bytes"), _timeout = timeout,
        _pool = {}, _pending = {}, _initial = copy_state(initial, 0), _state = initial,
        _finished = false }, metatable)
end
