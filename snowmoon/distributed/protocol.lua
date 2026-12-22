-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local dtype = require("snowmoon.core.dtype")
local memory = require("snowmoon.core.memory")
local tensor = require("snowmoon.core.tensor")

local protocol = {}
local int32 = dtype.resolve("int32")

function protocol.control(comm, values, maximum)
    local count = #values
    local gpu = tensor.state(tensor.new(values, { count }, { dtype = "int32", device = "cuda" }))
    comm:control(gpu.buffer.data, count, maximum)
    comm:wait()
    local host = memory.allocate(count, int32, "cpu")
    memory.copy(host, "cpu", gpu.buffer.data, "cuda", count * int32.bytes)
    return host
end

function protocol.matching_schema(group, text)
    local comm = group.comm
    local bytes = tonumber(protocol.control(comm, { #text }, true)[0])
    local gpu = tensor.state(tensor.empty({ math.ceil(bytes / int32.bytes) }, "cuda", "int32"))
    local host = memory.allocate(math.ceil(bytes / int32.bytes), int32, "cpu")
    if group.rank == 0 then
        ffi.fill(host, bytes, 0)
        ffi.copy(host, text, #text)
        memory.copy(gpu.buffer.data, "cuda", host, "cpu", bytes)
    end
    comm:broadcast(gpu.buffer.data, bytes, 0)
    comm:wait()
    memory.copy(host, "cpu", gpu.buffer.data, "cuda", bytes)
    local mismatch = ffi.string(host, bytes) ~= text
    assert(protocol.control(comm, { mismatch and 1 or 0 }, true)[0] == 0,
        "distributed replicas disagree on parameter or buffer names, shapes or dtypes")
end

return protocol
