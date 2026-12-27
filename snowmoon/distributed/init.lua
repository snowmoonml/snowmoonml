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

local collective_dtypes = { bfloat16 = true, float32 = true, float64 = true, int32 = true, int64 = true }

local function peer_rank(value, group, label)
    assert(integer(value, 0, group.size - 1), "ProcessGroup:" .. label .. " peer must be a rank in [0, size)")
    assert(value ~= group.rank, "ProcessGroup:" .. label .. " peer must differ from the current rank")
    return value
end

local function dense_shape(value)
    assert(type(value) == "table" and getmetatable(value) == nil,
        "ProcessGroup:recv shape must be a dense array")
    local count = 0
    for key in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key <= #value and key % 1 == 0,
            "ProcessGroup:recv shape must be a dense array")
        count = count + 1
    end
    assert(count == #value, "ProcessGroup:recv shape must be a dense array")
    local shape = {}
    for index = 1, #value do
        local extent = value[index]
        assert(type(extent) == "number" and extent >= 0 and extent < 2^53 and extent % 1 == 0,
            "ProcessGroup:recv shape entries must be non-negative exact integers")
        shape[index] = extent
    end
    return shape
end

local function collective_tensor(self, value, label, allow_readonly)
    eager("using a distributed collective")
    local group = group_state(self)
    local state = assert(tensor.state(value), "ProcessGroup:" .. label .. " expects a tensor")
    assert(state.buffer.device == "cuda", label .. " tensor must be on CUDA")
    assert(layout.is_contiguous(state), label .. " tensor must be contiguous")
    assert(collective_dtypes[state.buffer.dtype], label .. " tensor dtype is unsupported: " .. tostring(state.buffer.dtype))
    if not allow_readonly then
        assert(not state.buffer.readonly, label .. " tensor storage is read-only")
        tensor.assert_writable(state)
    end
    return group, state
end

function group_methods:all_gather(value)
    local group, state = collective_tensor(self, value, "all_gather", true)
    assert(not tape.recording(), "all_gather requires sm.no_grad")
    local shape = { group.size }
    for axis = 1, #state.shape do shape[#shape + 1] = state.shape[axis] end
    local result = tensor.empty(shape, "cuda", state.buffer.dtype)
    if state.count > 0 then
        local destination = tensor.state(result)
        group.comm:all_gather(state.buffer.data + state.offset, destination.buffer.data,
            state.count, state.buffer.dtype)
        group.comm:wait()
    end
    return result
end

function group_methods:reduce_scatter(value, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "ProcessGroup:reduce_scatter options must be a table")
    for key in pairs(options) do
        assert(key == "op", "unknown ProcessGroup:reduce_scatter option: " .. tostring(key))
    end
    local operation = options.op == nil and "sum" or options.op
    assert(operation == "sum" or operation == "average" or operation == "product",
        "ProcessGroup:reduce_scatter op must be sum, average, or product")
    local group, state = collective_tensor(self, value, "reduce_scatter", true)
    assert(not tape.recording(), "reduce_scatter requires sm.no_grad")
    assert(#state.shape >= 1 and state.shape[1] == group.size,
        "ProcessGroup:reduce_scatter input first dimension must equal group size")
    local shape = {}
    for axis = 2, #state.shape do shape[#shape + 1] = state.shape[axis] end
    local result = tensor.empty(shape, "cuda", state.buffer.dtype)
    local local_count = state.count / group.size
    if local_count > 0 then
        local destination = tensor.state(result)
        local method = operation == "average" and "reduce_scatter_average"
            or (operation == "product" and "reduce_scatter_product" or "reduce_scatter_sum")
        group.comm[method](group.comm, state.buffer.data + state.offset,
            destination.buffer.data, local_count, state.buffer.dtype)
        group.comm:wait()
    end
    return result
end

function group_methods:send(value, peer)
    local group, state = collective_tensor(self, value, "send", true)
    assert(not tape.recording(), "send requires sm.no_grad")
    peer = peer_rank(peer, group, "send")
    if state.count > 0 then
        group.comm:send(state.buffer.data + state.offset, state.count, state.buffer.dtype, peer)
        group.comm:wait()
    end
    return value
end

function group_methods:recv(peer, shape, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "ProcessGroup:recv options must be a table")
    for key in pairs(options) do
        assert(key == "dtype", "unknown ProcessGroup:recv option: " .. tostring(key))
    end
    local format = options.dtype == nil and "float32" or options.dtype
    assert(collective_dtypes[format], "ProcessGroup:recv dtype is unsupported: " .. tostring(format))
    local group = group_state(self)
    assert(not tape.recording(), "recv requires sm.no_grad")
    peer = peer_rank(peer, group, "recv")
    local target_shape = dense_shape(shape)
    local result = tensor.empty(target_shape, "cuda", format)
    local state = tensor.state(result)
    if state.count > 0 then
        group.comm:recv(state.buffer.data + state.offset, state.count, format, peer)
        group.comm:wait()
    end
    return result
end

function group_methods:gather(value, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "ProcessGroup:gather options must be a table")
    for key in pairs(options) do
        assert(key == "root", "unknown ProcessGroup:gather option: " .. tostring(key))
    end
    local root = options.root == nil and 0 or options.root
    local group, state = collective_tensor(self, value, "gather", true)
    assert(not tape.recording(), "gather requires sm.no_grad")
    assert(integer(root, 0, group.size - 1), "ProcessGroup:gather root must be a rank in [0, size)")
    local shape = { group.size }
    for axis = 1, #state.shape do shape[#shape + 1] = state.shape[axis] end
    local result = tensor.empty(shape, "cuda", state.buffer.dtype)
    if state.count > 0 then
        local destination = tensor.state(result)
        group.comm:all_gather(state.buffer.data + state.offset, destination.buffer.data,
            state.count, state.buffer.dtype)
        group.comm:wait()
    end
    if group.rank == root then return result end
    return nil
end

function group_methods:all_to_all(value)
    local group, state = collective_tensor(self, value, "all_to_all", true)
    assert(not tape.recording(), "all_to_all requires sm.no_grad")
    assert(#state.shape >= 1 and state.shape[1] == group.size,
        "ProcessGroup:all_to_all input first dimension must equal group size")
    local result = tensor.empty(state.shape, "cuda", state.buffer.dtype)
    local local_count = state.count / group.size
    if local_count > 0 then
        local destination = tensor.state(result)
        local format = dtype.resolve(state.buffer.dtype)
        local bytes = local_count * format.bytes
        local chunk = group.rank * local_count
        memory.copy(destination.buffer.data + destination.offset + chunk, "cuda",
            state.buffer.data + state.offset + chunk, "cuda", bytes, state.buffer)
        group.comm:all_to_all(state.buffer.data + state.offset, destination.buffer.data,
            local_count, state.buffer.dtype, group.rank, group.size)
        group.comm:wait()
    end
    return result
end

function group_methods:barrier()
    local group = group_state(self)
    assert(not tape.recording(), "barrier requires sm.no_grad")
    local slot = tensor.empty({ 1 }, "cuda", "int32")
    group.comm:control(tensor.state(slot).buffer.data, 1, false)
    group.comm:wait()
    return self
end

function group_methods:all_reduce(value, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "ProcessGroup:all_reduce options must be a table")
    for key in pairs(options) do
        assert(key == "op", "unknown ProcessGroup:all_reduce option: " .. tostring(key))
    end
    local operation = options.op == nil and "sum" or options.op
    assert(operation == "sum" or operation == "average" or operation == "product" or operation == "max" or operation == "min",
        "ProcessGroup:all_reduce op must be sum, average, product, max, or min")
    local group, state = collective_tensor(self, value, "all_reduce")
    assert(not tape.recording(), "all_reduce requires sm.no_grad")
    if state.count > 0 then
        group.comm:all_reduce(state.buffer.data + state.offset, state.count, state.buffer.dtype, operation)
        group.comm:wait()
        tensor.bump(state)
    end
    return value
end

function group_methods:broadcast(value, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "ProcessGroup:broadcast options must be a table")
    for key in pairs(options) do
        assert(key == "root", "unknown ProcessGroup:broadcast option: " .. tostring(key))
    end
    local root = options.root == nil and 0 or options.root
    local group, state = collective_tensor(self, value, "broadcast")
    assert(not tape.recording(), "broadcast requires sm.no_grad")
    assert(integer(root, 0, group.size - 1), "ProcessGroup:broadcast root must be a rank in [0, size)")
    if state.count > 0 then
        local format = dtype.resolve(state.buffer.dtype)
        group.comm:broadcast(state.buffer.data + state.offset, state.count * format.bytes, root)
        group.comm:wait()
        tensor.bump(state)
    end
    return value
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
