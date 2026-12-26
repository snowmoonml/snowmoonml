-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local nccl = require("snowmoon.backend.cuda.nccl")
local tape = require("snowmoon.autograd.tape")
local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")
local registry = require("snowmoon.ops.registry")

local distributed, group_methods, replica_methods = {}, {}, {}
local groups = setmetatable({}, { __mode = "k" })
local replicas = setmetatable({}, { __mode = "k" })
local bucket_bytes = 25 * 1024 * 1024
local protocol = require("snowmoon.distributed.protocol")
local context_parallel = require("snowmoon.distributed.context_parallel")
local sharded = require("snowmoon.distributed.sharded")
local control = protocol.control

local function eager(operation)
    capture.require_eager(operation)
    replay.reject(operation)
end

local function group_state(group)
    eager("using a distributed group")
    local state = groups[group]
    assert(state and state.comm.handle, "distributed group is closed or invalid")
    assert(not state.busy, "distributed group is running a sharded model call")
    return state
end

local function integer(value, minimum, maximum)
    return type(value) == "number" and value >= minimum and value <= maximum and value % 1 == 0
end

function distributed.unique_id()
    eager("creating an NCCL rendezvous ID")
    return nccl.unique_id()
end

function distributed.init(options)
    eager("creating a distributed group")
    assert(type(options) == "table", "distributed.init expects { id, rank, size }")
    for key in pairs(options) do
        assert(key == "id" or key == "rank" or key == "size", "unknown distributed option " .. tostring(key))
    end
    local rank, size = options.rank, options.size
    assert(integer(size, 1, 2^31 - 1), "distributed size must be a positive int32")
    assert(integer(rank, 0, size - 1), "distributed rank must be in [0, size)")
    local group = setmetatable({}, { __index = group_methods })
    groups[group] = { rank = rank, size = size, comm = nccl.init(options.id, rank, size) }
    return group
end

function group_methods:close()
    eager("closing a distributed group")
    local state = assert(groups[self], "invalid distributed group")
    assert(not state.busy, "distributed group is running a sharded model call")
    state.comm:close()
end

function group_methods:abort()
    eager("aborting a distributed group")
    assert(groups[self], "invalid distributed group").comm:abort()
end

local function describe(name, value)
    return ("%q %s %s"):format(name, value.buffer.dtype, table.concat(value.shape, ","))
end

local function inspect(model, mode)
    local entries, states, schema = {}, {}, { "snowmoon " .. mode }
    for name, value in model:named_parameters() do
        local state = assert(tensor.state(value), "distributed parameter must be a tensor")
        assert(state.buffer.device == "cuda", "distributed parameter must be on CUDA: " .. name)
        assert(state.buffer.dtype == "float32" or state.buffer.dtype == "float64",
            "distributed parameter must be float32 or float64: " .. name)
        entries[#entries + 1] = { name = name, parameter = value, state = state }
    end
    assert(#entries > 0, "distributed replica needs at least one parameter")
    table.sort(entries, function(a, b) return a.name < b.name end)
    for _, entry in ipairs(entries) do
        local suffix = ""
        if mode == "sharded" then
            assert(not tape.node(tape.graph(), entry.parameter), "sharded parameters must be leaves: " .. entry.name)
            entry.trainable = tape.requires_grad(entry.parameter)
            suffix = entry.trainable and " trained" or " frozen"
        end
        schema[#schema + 1] = "parameter " .. describe(entry.name, entry.state) .. suffix
    end

    local values, names = model:state_view(), {}
    for name in pairs(values) do names[#names + 1] = name end
    table.sort(names)
    for index, name in ipairs(names) do
        local state = tensor.state(values[name])
        assert(state.buffer.device == "cuda", "distributed model state must be on CUDA: " .. name)
        tensor.assert_writable(state)
        assert(layout.is_contiguous(state), "distributed model state must be contiguous: " .. name)
        states[index] = state
        schema[#schema + 1] = "state " .. describe(name, state)
    end
    local slots, install
    if mode == "sharded" then slots, install = model:_prepare_parameter_shards() end
    return entries, states, table.concat(schema, "\n"), slots, install
end

local function buckets_for(entries)
    local buckets, last = {}, {}
    for index, entry in ipairs(entries) do
        local state = entry.state
        local format = dtype.resolve(state.buffer.dtype)
        local bucket = last[format.name]
        if not bucket or (bucket.count + state.count) * format.bytes > bucket_bytes then
            bucket = { dtype = format.name, bytes = format.bytes, count = 0, entries = {} }
            buckets[#buckets + 1], last[format.name] = bucket, bucket
        end
        bucket.entries[#bucket.entries + 1] = { index = index, offset = bucket.count }
        bucket.count = bucket.count + state.count
    end
    return buckets
end

local function initialize(group, model, mode)
    local ok, entries, states, schema, slots, install = pcall(inspect, model, mode)
    if control(group.comm, { ok and 0 or 1 }, true)[0] ~= 0 then
        error(ok and "another rank has invalid distributed model state" or entries, 2)
    end
    protocol.matching_schema(group, schema)
    for _, state in ipairs(states) do
        if state.count > 0 then
            local bytes = state.count * dtype.resolve(state.buffer.dtype).bytes
            group.comm:broadcast(state.buffer.data + state.offset, bytes, 0)
        end
        tensor.bump(state)
    end
    group.comm:wait()
    return entries, schema, slots, install
end

function group_methods:shard(model)
    local group = group_state(self)
    local entries, schema, slots, install = initialize(group, model, "sharded")
    return sharded.new(group, model, entries, schema, slots, install)
end

function group_methods:context_parallel(options)
    local group = group_state(self)
    return context_parallel.new(group, options)
end

function group_methods:replicate(model)
    local group = group_state(self)
    local entries = initialize(group, model, "replica")
    local replica = setmetatable({}, { __index = replica_methods })
    replicas[replica] = { group = self, model = model, entries = entries, buckets = buckets_for(entries) }
    return replica
end

local function local_gradients(replica, flags)
    local names = {}
    for _, entry in ipairs(replica.entries) do names[entry.name] = entry end
    local count = 0
    for name, parameter in replica.model:named_parameters() do
        assert(names[name] and names[name].parameter == parameter, "distributed model parameters changed: " .. name)
        count = count + 1
    end
    assert(count == #replica.entries, "distributed model parameters changed")

    local gradients = {}
    for index, entry in ipairs(replica.entries) do
        local gradient = rawget(entry.parameter, "grad")
        if gradient ~= nil then
            local source, target = tensor.state(gradient), entry.state
            assert(source and source.buffer.device == "cuda" and source.buffer.dtype == target.buffer.dtype
                and layout.same_shape(source.shape, target.shape), "invalid distributed gradient: " .. entry.name)
        end
        gradients[index], flags[index + 1] = gradient or false, gradient and 1 or 0
    end
    return gradients
end

local function average(replica, comm, bucket, gradients, present, outputs)
    local packed = tensor.state(tensor.empty({ bucket.count }, "cuda", bucket.dtype))
    local views = {}
    for _, item in ipairs(bucket.entries) do
        local state = replica.entries[item.index].state
        local gradient = gradients[item.index]
        if present[item.index] > 0 then
            views[item.index] = tensor.alias(packed, state.shape, layout.contiguous(state.shape), item.offset, state.count)
        end
        if gradient then
            registry.copy_into(views[item.index], gradient)
        elseif state.count > 0 then
            memory.zero(packed.buffer.data + item.offset, "cuda", state.count * bucket.bytes)
        end
    end
    comm:average(packed.buffer.data, bucket.count, bucket.dtype)
    for _, item in ipairs(bucket.entries) do
        local view = views[item.index]
        if view then
            local shape = replica.entries[item.index].state.shape
            local gradient = tensor.empty(shape, "cuda", bucket.dtype)
            outputs[item.index] = registry.copy_into(gradient, view)
        end
    end
    return packed
end

local function sync(replica, comm)
    local flags = { 0 }
    for index = 1, #replica.entries do flags[index + 1] = 0 end
    local ok, gradients = pcall(local_gradients, replica, flags)
    flags[1] = ok and 0 or 1
    local present = control(comm, flags)
    if present[0] ~= 0 then
        error(ok and "another rank has an invalid distributed gradient or changed its parameters" or gradients, 2)
    end
    local outputs, owners = {}, {}
    for _, bucket in ipairs(replica.buckets) do
        for _, item in ipairs(bucket.entries) do
            if present[item.index] > 0 then
                owners[#owners + 1] = average(replica, comm, bucket, gradients, present, outputs)
                break
            end
        end
    end
    comm:wait()
    -- Keep the packed allocations alive until their copies and collectives finish.
    for index = 1, #owners do owners[index] = nil end
    for index, entry in ipairs(replica.entries) do rawset(entry.parameter, "grad", outputs[index]) end
end

function replica_methods:sync_gradients()
    local replica = assert(replicas[self], "invalid distributed replica")
    local group = group_state(replica.group)
    tape.no_grad(sync, replica, group.comm)
end

return distributed
