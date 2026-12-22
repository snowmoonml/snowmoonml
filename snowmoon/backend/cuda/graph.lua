-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local runtime = require("snowmoon.backend.cuda.runtime")
local streams = require("snowmoon.backend.cuda.stream")

ffi.cdef[[
int cudaStreamBeginCapture(void *stream, int mode);
int cudaStreamEndCapture(void *stream, void **graph);
int cudaGraphGetNodes(void *graph, void **nodes, size_t *count);
int cudaGraphDestroy(void *graph);
int cudaGraphInstantiateWithFlags(void **exec, void *graph, unsigned long long flags);
int cudaGraphExecDestroy(void *exec);
int cudaGraphLaunch(void *exec, void *stream);
]]

local graph = {}
local non_blocking = 1
local thread_local_capture = 1

local function record(api, stream, commands)
    local rt = api.cudart
    local result = ffi.new("void *[1]")
    api.check(rt.cudaStreamBeginCapture(stream, thread_local_capture), "cudaStreamBeginCapture")
    local ok, failure = pcall(function()
        for _, command in ipairs(commands) do
            api.check_driver(api.driver.cuLaunchKernel(command.handle, command.blocks, 1, 1,
                command.threads, 1, 1, 0, stream, command.parameters, nil), command.name)
        end
    end)
    local status = rt.cudaStreamEndCapture(stream, result)
    if not ok or status ~= 0 then
        if result[0] ~= nil then rt.cudaGraphDestroy(result[0]) end
        if not ok then error(failure, 0) end
        api.check(status, "cudaStreamEndCapture")
    end
    assert(result[0] ~= nil, "CUDA did not produce a native graph")
    return result[0]
end

function graph.instantiate(commands, owners, owner_stream)
    local api = runtime.load()
    local rt = api.cudart
    local stream = ffi.new("void *[1]")
    api.check(rt.cudaStreamCreateWithFlags(stream, non_blocking), "cudaStreamCreateWithFlags")
    local ok, result = pcall(record, api, stream[0], commands)
    local stream_status = rt.cudaStreamDestroy(stream[0])
    if not ok then error(result, 0) end

    local exec = ffi.new("void *[1]")
    local count = ffi.new("size_t[1]")
    local ready, problem = pcall(function()
        api.check(stream_status, "cudaStreamDestroy")
        api.check(rt.cudaGraphGetNodes(result, nil, count), "cudaGraphGetNodes")
        assert(tonumber(count[0]) == #commands, "CUDA graph did not capture every kernel")
        api.check(rt.cudaGraphInstantiateWithFlags(exec, result, 0), "cudaGraphInstantiateWithFlags")
    end)
    local destroy_status = rt.cudaGraphDestroy(result)
    if not ready then
        if exec[0] ~= nil then rt.cudaGraphExecDestroy(exec[0]) end
        error(problem, 0)
    end
    if destroy_status ~= 0 then
        rt.cudaGraphExecDestroy(exec[0])
        api.check(destroy_status, "cudaGraphDestroy")
    end

    local handle = ffi.gc(exec[0], function(pointer)
        pcall(streams.synchronize, owner_stream)
        rt.cudaGraphExecDestroy(pointer)
        -- Retain the captured device pointers and loaded kernel modules until destruction.
        return commands, owners
    end)
    return handle, tonumber(count[0])
end

function graph.launch(handle)
    local api = runtime.load()
    api.check(api.cudart.cudaGraphLaunch(handle, streams.handle()), "cudaGraphLaunch")
end

function graph.destroy(handle, owner_stream)
    local api = runtime.load()
    local synchronized, failure = pcall(streams.synchronize, owner_stream)
    local status = api.cudart.cudaGraphExecDestroy(handle)
    api.check(status, "cudaGraphExecDestroy")
    ffi.gc(handle, nil)
    if not synchronized then return failure end
end

return graph
