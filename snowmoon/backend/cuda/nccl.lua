-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local runtime = require("snowmoon.backend.cuda.runtime")
local stream = require("snowmoon.backend.cuda.stream")

ffi.cdef[[
typedef struct { char bytes[128]; } sm_nccl_id;
const char *ncclGetErrorString(int status);
int ncclGetVersion(int *version);
int ncclGetUniqueId(sm_nccl_id *id);
int ncclCommInitRank(void **comm, int count, sm_nccl_id id, int rank);
int ncclCommFinalize(void *comm);
int ncclCommDestroy(void *comm);
int ncclCommAbort(void *comm);
int ncclCommGetAsyncError(void *comm, int *status);
int ncclAllReduce(const void *send, void *recv, size_t count, int dtype, int op, void *comm, void *stream);
int ncclBroadcast(const void *send, void *recv, size_t count, int dtype, int root, void *comm, void *stream);
int ncclAllGather(const void *send, void *recv, size_t count, int dtype, void *comm, void *stream);
int ncclReduceScatter(const void *send, void *recv, size_t count, int dtype, int op, void *comm, void *stream);
int ncclSend(const void *send, size_t count, int dtype, int peer, void *comm, void *stream);
int ncclRecv(void *recv, size_t count, int dtype, int peer, void *comm, void *stream);
int ncclGroupStart(void);
int ncclGroupEnd(void);
int usleep(unsigned int usec);
]]

local nccl, methods = {}, {}
local library
local uint8, int32 = 1, 2
local sum, product, max, min, avg, in_progress = 0, 1, 2, 3, 4, 7
local operations = { sum = sum, average = avg, product = product, max = max, min = min }
local datatypes = { bfloat16 = 9, float32 = 7, float64 = 8, int32 = 2, int64 = 4 }
local datatype_bytes = { bfloat16 = 2, float32 = 4, float64 = 8, int32 = 4, int64 = 8 }
local timeout = 60

local function check(lib, status, operation)
    if status ~= 0 then error(operation .. ": " .. ffi.string(lib.ncclGetErrorString(status)), 2) end
end

local function load()
    if not library then
        assert(ffi.os == "Linux", "NCCL requires Linux with NVIDIA GPUs")
        local directory = os.getenv("SNOWMOON_NCCL_LIB_DIR")
        local name = directory and (directory .. "/libnccl.so.2") or "libnccl.so.2"
        local ok, lib = pcall(ffi.load, name)
        assert(ok, "could not load NCCL (" .. name .. "): " .. tostring(lib))
        local version = ffi.new("int[1]")
        check(lib, lib.ncclGetVersion(version), "ncclGetVersion")
        assert(version[0] >= 21900, "Snowmoon requires NCCL 2.19 or newer")
        library = lib
    end
    return library
end

function nccl.validate_id(id)
    assert(type(id) == "string" and #id == 256 and not id:find("[^%x]"), "invalid NCCL rendezvous ID")
end

function nccl.unique_id()
    local lib = load()
    local id = ffi.new("sm_nccl_id[1]")
    check(lib, lib.ncclGetUniqueId(id), "ncclGetUniqueId")
    return (ffi.string(id[0].bytes, 128):gsub(".", function(byte) return ("%02x"):format(byte:byte()) end))
end

local function active(self)
    local comm = self.handle
    assert(comm, "NCCL group is closed")
    return comm
end

function methods:abort()
    local comm = self.handle
    if not comm then return end
    self.handle = nil
    check(self.lib, self.lib.ncclCommAbort(ffi.gc(comm, nil)), "ncclCommAbort")
end

local function wait(self, operation, owner)
    local deadline = os.time() + timeout
    local comm, lib, result = active(self), self.lib, self.result
    while true do
        check(lib, lib.ncclCommGetAsyncError(comm, result), "ncclCommGetAsyncError")
        if result[0] ~= in_progress then
            check(lib, result[0], operation)
            if not owner or owner:query() then return end
        end
        assert(os.time() < deadline, operation .. " timed out")
        ffi.C.usleep(100)
    end
end

local function finish(self, operation, status, owner)
    local ok, message = pcall(function()
        if status ~= in_progress then check(self.lib, status, operation) end
        wait(self, operation, owner)
    end)
    if not ok then
        pcall(methods.abort, self)
        error(message, 0)
    end
end

function nccl.init(id, rank, size)
    nccl.validate_id(id)
    local lib = load()
    runtime.load()
    local input, output = ffi.new("sm_nccl_id[1]"), ffi.new("void *[1]")
    ffi.copy(input[0].bytes, (id:gsub("..", function(byte) return string.char(tonumber(byte, 16)) end)), 128)
    local status = lib.ncclCommInitRank(output, size, input[0], rank)
    if status ~= in_progress then check(lib, status, "ncclCommInitRank") end
    assert(output[0] ~= nil, "ncclCommInitRank returned a null communicator")
    local handle = ffi.gc(output[0], function(comm) lib.ncclCommAbort(comm) end)
    local group = setmetatable({ lib = lib, handle = handle, result = ffi.new("int[1]") }, { __index = methods })
    finish(group, "ncclCommInitRank", status)
    return group
end

local function submitted(self, operation, status)
    if status ~= 0 then finish(self, operation, status) end
end

function methods:broadcast(pointer, bytes, root)
    local comm = active(self)
    if bytes == 0 then return end
    submitted(self, "ncclBroadcast", self.lib.ncclBroadcast(pointer, pointer, bytes, uint8, root, comm, stream.handle()))
end

function methods:control(pointer, count, maximum)
    local comm = active(self)
    submitted(self, "ncclAllReduce", self.lib.ncclAllReduce(pointer, pointer, count, int32,
        maximum and max or sum, comm, stream.handle()))
end

function methods:average(pointer, count, dtype)
    self:all_reduce(pointer, count, dtype, "average")
end

function methods:all_reduce(pointer, count, dtype, operation)
    local comm = active(self)
    if count == 0 then return end
    local op = assert(operations[operation or "sum"], "unsupported NCCL reduction operation")
    submitted(self, "ncclAllReduce", self.lib.ncclAllReduce(pointer, pointer, count,
        assert(datatypes[dtype]), op, comm, stream.handle()))
end

function methods:all_gather(source, destination, count, dtype)
    local comm = active(self)
    if count == 0 then return end
    submitted(self, "ncclAllGather", self.lib.ncclAllGather(source, destination, count,
        assert(datatypes[dtype]), comm, stream.handle()))
end

function methods:reduce_scatter_average(source, destination, count, dtype)
    local comm = active(self)
    if count == 0 then return end
    submitted(self, "ncclReduceScatter", self.lib.ncclReduceScatter(source, destination, count,
        assert(datatypes[dtype]), avg, comm, stream.handle()))
end

function methods:reduce_scatter_sum(source, destination, count, dtype)
    local comm = active(self)
    if count == 0 then return end
    submitted(self, "ncclReduceScatter", self.lib.ncclReduceScatter(source, destination, count,
        assert(datatypes[dtype]), sum, comm, stream.handle()))
end

function methods:reduce_scatter_product(source, destination, count, dtype)
    local comm = active(self)
    if count == 0 then return end
    submitted(self, "ncclReduceScatter", self.lib.ncclReduceScatter(source, destination, count,
        assert(datatypes[dtype]), product, comm, stream.handle()))
end

function methods:send(pointer, count, dtype, peer)
    local comm = active(self)
    if count == 0 then return end
    submitted(self, "ncclSend", self.lib.ncclSend(pointer, count, assert(datatypes[dtype]), peer, comm, stream.handle()))
end

function methods:recv(pointer, count, dtype, peer)
    local comm = active(self)
    if count == 0 then return end
    submitted(self, "ncclRecv", self.lib.ncclRecv(pointer, count, assert(datatypes[dtype]), peer, comm, stream.handle()))
end

function methods:all_to_all(source, destination, count, dtype, rank, size)
    local comm = active(self)
    if count == 0 then return end
    local dt = assert(datatypes[dtype])
    local chunk_bytes = count * assert(datatype_bytes[dtype])
    local source_bytes = ffi.cast("uint8_t *", source)
    local destination_bytes = ffi.cast("uint8_t *", destination)
    local lib = self.lib
    local status = lib.ncclGroupStart()
    if status ~= 0 then check(lib, status, "ncclGroupStart") end
    if rank ~= nil and status == 0 then
        for peer = 0, size - 1 do
            if peer ~= rank then
                status = lib.ncclSend(source_bytes + peer * chunk_bytes, count, dt, peer, comm, stream.handle())
                if status ~= 0 then break end
            end
        end
        if status == 0 then
            for peer = 0, size - 1 do
                if peer ~= rank then
                    status = lib.ncclRecv(destination_bytes + peer * chunk_bytes, count, dt, peer, comm, stream.handle())
                    if status ~= 0 then break end
                end
            end
        end
    end
    local end_status = lib.ncclGroupEnd()
    if status == 0 then status = end_status end
    if status ~= 0 then finish(self, "ncclAllToAll", status) end
end

function methods:ring_exchange(source, destination, count, dtype, send_peer, receive_peer)
    local comm = active(self)
    if count == 0 then return end
    local lib = self.lib
    local status = lib.ncclGroupStart()
    if status ~= 0 then check(lib, status, "ncclGroupStart") end
    status = lib.ncclSend(source, count, assert(datatypes[dtype]), send_peer, comm, stream.handle())
    if status == 0 then
        status = lib.ncclRecv(destination, count, assert(datatypes[dtype]), receive_peer, comm, stream.handle())
    end
    local end_status = lib.ncclGroupEnd()
    if status == 0 then status = end_status end
    finish(self, "ncclRingExchange", status, stream.current())
end

function methods:wait()
    finish(self, "NCCL collective", 0, stream.current())
end

function methods:close()
    local comm = self.handle
    if not comm then return end
    finish(self, "ncclCommFinalize", self.lib.ncclCommFinalize(comm))
    self.handle = nil
    check(self.lib, self.lib.ncclCommDestroy(ffi.gc(comm, nil)), "ncclCommDestroy")
end

return nccl
