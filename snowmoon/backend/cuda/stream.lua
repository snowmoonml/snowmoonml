-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")
local runtime = require("snowmoon.backend.cuda.runtime")

ffi.cdef[[
int cudaStreamCreateWithFlags(void **stream, unsigned int flags);
int cudaStreamDestroy(void *stream);
int cudaStreamSynchronize(void *stream);
int cudaStreamQuery(void *stream);
int cudaStreamWaitEvent(void *stream, void *event, unsigned int flags);
int cudaEventCreateWithFlags(void **event, unsigned int flags);
int cudaEventDestroy(void *event);
int cudaEventRecord(void *event, void *stream);
int cudaEventQuery(void *event);
int cudaEventSynchronize(void *event);
int cudaEventElapsedTime(float *ms, void *start, void *stop);
]]

local stream = {}
local methods, event_methods = {}, {}
local states, events = setmetatable({}, { __mode = "k" }), setmetatable({}, { __mode = "k" })
local owners = setmetatable({}, { __mode = "k" })
local scopes = setmetatable({}, { __mode = "k" })
local live = {}
local main = {}
local default = setmetatable({}, { __index = methods })
local default_state = { default = true }
states[default] = default_state
local live_count = 0
local not_ready = 600

local function thread()
    return coroutine.running() or main
end

local function guard(operation)
    capture.require_eager(operation)
    replay.reject(operation)
end

function stream.current()
    return scopes[thread()] or default
end

local function state_for(value)
    local state = states[value]
    assert(state and not state.closed, "CUDA stream is closed or invalid")
    return state
end

function stream.handle()
    if live_count == 0 then return nil end
    return state_for(stream.current()).handle
end

function stream.default()
    return default
end

function stream.multistream()
    return live_count > 0
end

function stream.synchronize(owner)
    local state = states[owner or stream.current()]
    assert(state, "invalid CUDA stream")
    if state.closed then return end
    local api = runtime.load()
    api.check(api.cudart.cudaStreamSynchronize(state.handle), "cudaStreamSynchronize")
end

function stream.resources()
    if live_count == 0 then return nil end
    return state_for(stream.current()).resources
end

local function release(state)
    local api, rt = state.api, state.api.cudart
    api.check(rt.cudaStreamSynchronize(state.handle), "cudaStreamSynchronize before close")
    for key, resource in pairs(state.resources) do
        resource.close()
        state.resources[key] = nil
    end
    api.check(rt.cudaStreamDestroy(state.handle), "cudaStreamDestroy")
    live[state] = nil
    live_count = live_count - 1
    state.closed, state.handle = true, nil
end

function stream.new()
    guard("creating a CUDA stream")
    local api = runtime.load()
    local output = ffi.new("void *[1]")
    api.check(api.cudart.cudaStreamCreateWithFlags(output, 1), "cudaStreamCreateWithFlags")
    local value = setmetatable({}, { __index = methods })
    local state = { api = api, handle = output[0], resources = {}, users = setmetatable({}, { __mode = "k" }) }
    states[value], live[state] = state, true
    live_count = live_count + 1
    -- The registry keeps the native handle visible to the allocator until its
    -- finalizer has actually synchronized and removed it.
    owners[value] = ffi.gc(ffi.new("uint8_t[1]"), function() pcall(release, state) end)
    return value
end

function methods:scope(fn, ...)
    guard("changing the CUDA stream")
    assert(type(fn) == "function", "CUDA stream scope expects a function")
    local state, key = state_for(self), thread()
    local previous = scopes[key]
    if state.users then state.users[key] = (state.users[key] or 0) + 1 end
    scopes[key] = self
    local function finish(ok, ...)
        scopes[key] = previous
        if state.users then
            local count = state.users[key] - 1
            state.users[key] = count > 0 and count or nil
        end
        if not ok then error((...), 0) end
        return ...
    end
    return finish(pcall(fn, ...))
end

function methods:synchronize()
    guard("synchronizing a CUDA stream")
    state_for(self)
    stream.synchronize(self)
end

local function ready(api, status, operation)
    if status == not_ready then return false end
    api.check(status, operation)
    return true
end

function methods:query()
    guard("querying a CUDA stream")
    local state = state_for(self)
    local api = runtime.load()
    return ready(api, api.cudart.cudaStreamQuery(state.handle), "cudaStreamQuery")
end

function methods:close()
    guard("closing a CUDA stream")
    local state = states[self]
    if not state or state.closed then return end
    assert(not state.default, "the default CUDA stream cannot be closed")
    assert(next(state.users) == nil, "cannot close a scoped CUDA stream")
    release(state)
    ffi.gc(owners[self], nil)
    owners[self] = nil
end

local function event(timing)
    local api = runtime.load()
    local output = ffi.new("void *[1]")
    api.check(api.cudart.cudaEventCreateWithFlags(output, timing and 0 or 2), "cudaEventCreateWithFlags")
    return ffi.gc(output[0], function(handle) api.cudart.cudaEventDestroy(handle) end)
end

local function event_state(value)
    return assert(events[value], "CUDA event is closed or invalid")
end

function stream.event(options)
    guard("creating a CUDA event")
    assert(options == nil or type(options) == "table", "expected CUDA event options")
    local timing = false
    for key, value in pairs(options or {}) do
        assert(key == "timing" and type(value) == "boolean", "invalid CUDA event option: " .. tostring(key))
        timing = value
    end
    local value = setmetatable({}, { __index = event_methods })
    events[value] = { handle = event(timing), timing = timing }
    return value
end

function event_methods:record(owner)
    guard("recording a CUDA event")
    local state = event_state(self)
    local owner_state = state_for(owner or stream.current())
    local api = runtime.load()
    api.check(api.cudart.cudaEventRecord(state.handle, owner_state.handle), "cudaEventRecord")
    state.recorded = true
    return self
end

function methods:wait_event(marker)
    guard("waiting on a CUDA event")
    local owner, point = state_for(self), event_state(marker)
    assert(point.recorded, "CUDA event must be recorded before waiting")
    local api = runtime.load()
    api.check(api.cudart.cudaStreamWaitEvent(owner.handle, point.handle, 0), "cudaStreamWaitEvent")
end

function methods:wait_stream(source)
    guard("waiting on a CUDA stream")
    state_for(self)
    state_for(source)
    if self == source then return end
    local marker = stream.event():record(source)
    self:wait_event(marker)
    marker:close()
end

function stream.synchronize_device()
    guard("synchronizing CUDA")
    local api = runtime.load()
    api.check(api.cudart.cudaDeviceSynchronize(), "cudaDeviceSynchronize")
end

function event_methods:query()
    guard("querying a CUDA event")
    local state = event_state(self)
    local api = runtime.load()
    return ready(api, api.cudart.cudaEventQuery(state.handle), "cudaEventQuery")
end

function event_methods:synchronize()
    guard("synchronizing a CUDA event")
    local state = event_state(self)
    local api = runtime.load()
    api.check(api.cudart.cudaEventSynchronize(state.handle), "cudaEventSynchronize")
end

function event_methods:elapsed_time(finish)
    guard("timing CUDA events")
    local first, last = event_state(self), event_state(finish)
    assert(first.timing and last.timing and first.recorded and last.recorded,
        "elapsed_time requires two recorded timing events")
    local api = runtime.load()
    local result = ffi.new("float[1]")
    api.check(api.cudart.cudaEventElapsedTime(result, first.handle, last.handle), "cudaEventElapsedTime")
    return tonumber(result[0])
end

local function release_event(api, handle)
    api.check(api.cudart.cudaEventDestroy(handle), "cudaEventDestroy")
    ffi.gc(handle, nil)
end

function event_methods:close()
    guard("closing a CUDA event")
    local state = events[self]
    if not state then return end
    release_event(runtime.load(), state.handle)
    events[self] = nil
end

function stream.fence()
    local api, pending = runtime.load(), {}
    local record = api.cudart.cudaEventRecord
    local function insert(state)
        local marker = event(false)
        if not state.closed then
            api.check(record(marker, state.handle), "cudaEventRecord for allocator")
            pending[#pending + 1] = marker
        end
    end
    insert(default_state)
    for state in pairs(live) do insert(state) end
    return pending
end

function stream.fence_ready(pending)
    local api = runtime.load()
    for _, marker in ipairs(pending) do
        if not ready(api, api.cudart.cudaEventQuery(marker), "cudaEventQuery for allocator") then return false end
    end
    return true
end

function stream.release_fence(pending)
    local api = runtime.load()
    for _, marker in ipairs(pending) do release_event(api, marker) end
end

return stream
