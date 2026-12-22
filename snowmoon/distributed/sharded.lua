-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local backward = require("snowmoon.autograd.backward")
local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local forward = require("snowmoon.autograd.forward")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local protocol = require("snowmoon.distributed.protocol")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local sharded, methods = {}, {}
local models = setmetatable({}, { __mode = "k" })

local function state_for(model)
    return assert(models[model], "invalid sharded model")
end

local function guard(group)
    capture.require_eager("using a sharded model")
    replay.reject("using a sharded model")
    assert(group.comm.handle, "distributed group is closed")
    assert(not group.busy, "distributed group is running a sharded model call")
end

local function blank(count, format)
    return tensor.empty({ count }, "cuda", format)
end

local function allocate_shards(group, entries, slots)
    local records, parameters = {}, {}
    for _, entry in ipairs(entries) do
        local state = entry.state
        local format = dtype.resolve(state.buffer.dtype)
        local part = math.ceil(state.count / group.size)
        local offset = math.min(group.rank * part, state.count)
        local count = math.min(part, state.count - offset)
        local shard = blank(count, format.name)
        if count > 0 then
            memory.copy(tensor.state(shard).buffer.data, "cuda", state.buffer.data + state.offset + offset,
                "cuda", count * format.bytes, state)
            if entry.trainable then
                tape.require_grad(shard, true)
                parameters[#parameters + 1] = shard
            end
        end
        records[#records + 1] = { name = entry.name, slot = slots[entry.parameter], shard = shard, count = count,
            part = part, total = state.count, shape = state.shape, strides = layout.contiguous(state.shape),
            format = format, trainable = entry.trainable }
    end
    return records, parameters
end

function sharded.new(group, model, entries, schema, slots, install)
    local ok, records, parameters = pcall(allocate_shards, group, entries, slots)
    if protocol.control(group.comm, { ok and 0 or 1 }, true)[0] ~= 0 then
        error(ok and "another rank could not allocate its parameter shards" or records, 2)
    end
    local buffers = {}
    for name, buffer, persistent in model:named_buffers() do
        if persistent then buffers[name] = buffer end
    end
    install()
    local object = setmetatable({}, { __index = methods })
    models[object] = { group = group, model = model, schema = schema, records = records,
        parameters = parameters, buffers = buffers }
    return object
end

function methods:parameters()
    return layout.copy(state_for(self).parameters)
end

function methods:named_parameters()
    local records = state_for(self).records
    local index = 0
    return function()
        for next_index = index + 1, #records do
            local record = records[next_index]
            if record.trainable and record.count > 0 then
                index = next_index
                return record.name, record.shard
            end
        end
        index = #records
    end
end

local function gather(group, record)
    local total = record.part * group.size
    local buffer = tensor.state(blank(total, record.format.name))
    if total > 0 then
        local output = buffer.buffer.data
        local source = tensor.state(record.shard).buffer.data
        if record.count ~= record.part then
            local padded = output + group.rank * record.part
            if record.count > 0 then memory.copy(padded, "cuda", source, "cuda", record.count * record.format.bytes) end
            memory.zero(padded + record.count, "cuda", (record.part - record.count) * record.format.bytes)
            source = padded
        end
        group.comm:all_gather(source, output, record.part, record.format.name)
    end
    buffer.buffer.readonly = true
    return tensor.alias(buffer, record.shape, record.strides, 0, record.total)
end

local function scatter(group, record, gradient)
    local format = record.format
    local total = record.part * group.size
    local input = gradient and tensor.state(gradient)
    local packed
    if not input or total ~= record.total or not layout.is_contiguous(input) then
        packed = tensor.state(blank(total, format.name))
        local start = 0
        if input then
            local view = tensor.alias(packed, record.shape, record.strides, 0, record.total)
            registry.copy_into(view, gradient)
            start = record.total
        end
        if start < total then
            memory.zero(packed.buffer.data + start, "cuda", (total - start) * format.bytes)
        end
        input = packed
    end
    local reduced = blank(record.part, format.name)
    local result = tensor.state(reduced)
    group.comm:reduce_scatter_average(input.buffer.data + input.offset, result.buffer.data, record.part, format.name)
    if record.count == record.part then return reduced, packed end
    if record.count == 0 then return nil, packed, reduced end
    local output = blank(record.count, format.name)
    memory.copy(tensor.state(output).buffer.data, "cuda", result.buffer.data, "cuda", record.count * format.bytes, result)
    return output, packed, reduced
end

local function train(state, bindings, fn, ...)
    local graph = { single_use = true }
    local function run(model, ...)
        local loss = fn(model, ...)
        local result = tensor.state(loss)
        assert(result and #result.shape == 0 and result.buffer.device == "cuda" and dtype.is_floating(result.buffer.dtype),
            "sharded backward expects a scalar CUDA loss")
        local partials = {}
        if tape.requires_grad(loss) then
            partials = tape.scope(graph, false, backward.run, graph, loss, nil, nil, nil, true)
        end
        return tape.no_grad(function() return loss:clone() end), partials
    end
    return tape.scope(graph, true, function(...)
        for _, record in ipairs(state.records) do
            if record.trainable then tape.require_grad(bindings[record.slot], true) end
        end
        return state.model:_with_parameter_shards(bindings, run, ...)
    end, ...)
end

local function evaluate(state, bindings, fn, ...)
    return tape.no_grad(function(...)
        local value = state.model:_with_parameter_shards(bindings, fn, ...)
        assert(tensor.state(value), "sharded evaluate expects a tensor result")
        return value:clone()
    end, ...)
end

local function reduce(state, bindings, ok, partials)
    local group = state.group
    local flags, gradients = { ok and 0 or 1 }, {}
    for index, record in ipairs(state.records) do
        local full = bindings[record.slot]
        local gradient = ok and partials[full]
        local source = gradient and tensor.state(gradient)
        if gradient and (not source or source.buffer.dtype ~= record.format.name or source.buffer.device ~= "cuda"
                or not layout.same_shape(source.shape, record.shape)) then
            flags[1] = 1
        end
        local existing = rawget(record.shard, "grad")
        if existing ~= nil then
            local previous = tensor.state(existing)
            if not previous or previous.buffer.dtype ~= record.format.name or previous.buffer.device ~= "cuda"
                    or not layout.same_shape(previous.shape, { record.count }) then
                flags[1] = 1
            end
        end
        if record.trainable then gradients[index] = gradient end
        flags[index + 1] = gradients[index] and 1 or 0
    end
    local present = protocol.control(group.comm, flags)
    if present[0] ~= 0 then
        return false
    end

    local updates, scratch = {}, {}
    for index, record in ipairs(state.records) do
        if present[index] > 0 and record.total > 0 then
            local output, packed, reduced = scatter(group, record, gradients[index])
            scratch[#scratch + 1] = { packed, reduced }
            if output then
                local existing = rawget(record.shard, "grad")
                updates[record.shard] = existing and registry.call("add", existing, output) or output
            end
        end
    end
    group.comm:wait()
    -- Keep the collective inputs and padded outputs alive until the stream is ready.
    for index = 1, #scratch do scratch[index] = nil end
    for parameter, gradient in pairs(updates) do rawset(parameter, "grad", gradient) end
    return true
end

local function call(state, training, fn, ...)
    local bindings, group = {}, state.group
    for _, record in ipairs(state.records) do bindings[record.slot] = gather(group, record) end
    group.comm:wait()
    local run = training and train or evaluate
    local ok, result, partials = pcall(run, state, bindings, fn, ...)
    if training then
        local success = tape.no_grad(reduce, state, bindings, ok, partials)
        if not success then error(ok and "a rank has an invalid sharded gradient or failed its loss callback" or result, 0) end
    else
        local failed = protocol.control(group.comm, { ok and 0 or 1 }, true)[0] ~= 0
        if failed then error(ok and "a rank failed its sharded evaluate callback" or result, 0) end
    end
    return result
end

local function window(self, training, fn, ...)
    local state = state_for(self)
    guard(state.group)
    assert(type(fn) == "function", "sharded model call expects a function")
    assert(not tape.graph().functional and not forward.active(),
        "sharded model calls are unavailable inside gradient transforms")
    state.group.busy = true
    local ok, result = pcall(call, state, training, fn, ...)
    state.group.busy = false
    if not ok then error(result, 0) end
    return result
end

function methods:backward(fn, ...)
    return window(self, true, fn, ...)
end

function methods:evaluate(fn, ...)
    return window(self, false, fn, ...)
end

local function tensors(state)
    local values = {}
    for _, record in ipairs(state.records) do values["parameter." .. record.name] = record.shard end
    for name, value in pairs(state.buffers) do values["buffer." .. name] = value end
    return values
end

function methods:state_dict()
    local state = state_for(self)
    guard(state.group)
    local values = tape.no_grad(function()
        local copies = tensors(state)
        for name, value in pairs(copies) do copies[name] = value:to("cpu") end
        return copies
    end)
    return { format = 1, size = state.group.size, rank = state.group.rank, schema = state.schema, tensors = values }
end

function methods:prepare_load_state_dict(saved)
    local state = state_for(self)
    guard(state.group)
    assert(type(saved) == "table" and saved.format == 1 and saved.rank == state.group.rank
        and saved.size == state.group.size and saved.schema == state.schema and type(saved.tensors) == "table",
        "sharded checkpoint rank, world size, or model schema mismatch")
    local values, staged = tensors(state), {}
    for name, value in pairs(values) do
        local target, source = tensor.state(value), tensor.state(saved.tensors[name])
        assert(source and target.buffer.dtype == source.buffer.dtype and layout.same_shape(target.shape, source.shape),
            "sharded checkpoint tensor mismatch: " .. name)
        staged[name] = saved.tensors[name]:to("cuda")
    end
    for name in pairs(saved.tensors) do
        assert(values[name], "unexpected sharded checkpoint tensor: " .. tostring(name))
    end
    return function()
        guard(state.group)
        tape.no_grad(function()
            for name, value in pairs(values) do registry.copy_into(value, staged[name]) end
            for _, parameter in ipairs(state.parameters) do rawset(parameter, "grad", nil) end
        end)
    end
end

function methods:load_state_dict(saved)
    self:prepare_load_state_dict(saved)()
end

return sharded
