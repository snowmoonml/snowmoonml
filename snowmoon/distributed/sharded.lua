-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local backward = require("snowmoon.autograd.backward")
local capture = require("snowmoon.core.capture")
local checkpoint_file = require("snowmoon.core.checkpoint_file")
local codec = require("snowmoon.core.codec")
local dtype = require("snowmoon.core.dtype")
local forward = require("snowmoon.autograd.forward")
local json = require("snowmoon.core.json")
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

function methods:global_state_dict()
    local state = state_for(self)
    guard(state.group)
    local group = state.group
    local values = {}
    for _, record in ipairs(state.records) do
        values["parameter." .. record.name] = gather(group, record)
    end
    group.comm:wait()
    local copies = {}
    tape.no_grad(function()
        for name, value in pairs(values) do copies[name] = value:to("cpu") end
        for name, value in pairs(state.buffers) do copies["buffer." .. name] = value:to("cpu") end
    end)
    return { format = 1, global = true, schema = state.schema, tensors = copies }
end

local function trainable_records(state)
    local records = {}
    for _, record in ipairs(state.records) do
        if record.trainable then records[#records + 1] = record end
    end
    table.sort(records, function(left, right) return left.name < right.name end)
    return records
end

local function optimizer_records(state, optimizer)
    assert(type(optimizer) == "table" and type(optimizer.parameters) == "function"
        and type(optimizer.state_dict) == "function" and type(optimizer.prepare_load_state_dict) == "function",
        "expected a Snowmoon optimizer")
    local shard_records = {}
    for _, record in ipairs(state.records) do
        if record.trainable and record.count > 0 then shard_records[record.shard] = record end
    end
    local parameters = optimizer:parameters()
    layout.dense_length(parameters, "sharded optimizer parameters", function(value)
        return tensor.state(value)
    end)
    local mapped, seen = {}, {}
    for index, parameter in ipairs(parameters) do
        local record = shard_records[parameter]
        assert(record and not seen[record],
            "optimizer parameters must match the sharded model trainable parameter shards")
        seen[record], mapped[index] = true, record
    end
    return parameters, mapped
end

local function broadcast_text(group, text)
    local comm = group.comm
    local length_tensor = tensor.full({ 1 }, group.rank == 0 and #(text or "") or 0,
        { dtype = "int32", device = "cuda" })
    comm:broadcast(tensor.state(length_tensor).buffer.data, 4, 0)
    comm:wait()
    local host_length = memory.allocate(1, dtype.resolve("int32"), "cpu")
    memory.copy(host_length, "cpu", tensor.state(length_tensor).buffer.data, "cuda", 4)
    local length = host_length[0]
    if length == 0 then return "" end
    local padded = math.ceil(length / 4) * 4
    local gpu = blank(padded / 4, "int32")
    local gpu_state = tensor.state(gpu)
    local host = memory.allocate(padded / 4, dtype.resolve("int32"), "cpu")
    ffi.fill(host, padded, 0)
    if group.rank == 0 then ffi.copy(host, text, length) end
    memory.copy(gpu_state.buffer.data, "cuda", host, "cpu", padded)
    comm:broadcast(gpu_state.buffer.data, padded, 0)
    comm:wait()
    memory.copy(host, "cpu", gpu_state.buffer.data, "cuda", padded)
    return ffi.string(host, length)
end

local function broadcast_number(group, value)
    local buffer = tensor.full({ 1 }, group.rank == 0 and value or 0,
        { dtype = "float64", device = "cuda" })
    local state = tensor.state(buffer)
    group.comm:broadcast(state.buffer.data, 8, 0)
    group.comm:wait()
    local host = memory.allocate(1, dtype.resolve("float64"), "cpu")
    memory.copy(host, "cpu", state.buffer.data, "cuda", 8)
    return host[0]
end

local function gather_optimizer_tensor(group, record, value)
    local part = record.part
    local total = part * group.size
    local output = blank(total, record.format.name)
    local packed = blank(part, record.format.name)
    if value ~= nil and record.count > 0 then
        local state = assert(tensor.state(value), "sharded optimizer state tensor is missing for " .. record.name)
        assert(#state.shape == 1 and state.shape[1] == record.count
            and state.buffer.dtype == record.format.name and state.buffer.device == "cuda",
            "sharded optimizer state tensor mismatch for " .. record.name)
        local view = tensor.alias(tensor.state(packed), { record.count }, { 1 }, 0, record.count)
        registry.copy_into(view, value)
    end
    if record.count < part then
        memory.zero(tensor.state(packed).buffer.data + record.count, "cuda",
            (part - record.count) * record.format.bytes)
    end
    group.comm:all_gather(tensor.state(packed).buffer.data, tensor.state(output).buffer.data,
        part, record.format.name)
    group.comm:wait()
    local full = tensor.alias(tensor.state(output), { record.total }, { 1 }, 0, record.total)
    return full:to("cpu")
end

local function describe_optimizer_state(record, value)
    local descriptor = { record = record, state = value, fields = {} }
    if value ~= false and value ~= nil then
        assert(type(value) == "table", "invalid optimizer state for " .. record.name)
        assert(type(value.step) == "number", "invalid optimizer step for " .. record.name)
        descriptor.fields[1] = { name = "step", kind = "scalar" }
        local names = {}
        for key in pairs(value) do
            assert(type(key) == "string", "invalid optimizer state field for " .. record.name)
            if key ~= "step" then names[#names + 1] = key end
        end
        table.sort(names)
        for _, key in ipairs(names) do
            local field = value[key]
            local field_state = tensor.state(field)
            if field_state then
                assert(#field_state.shape == 1 and field_state.shape[1] == record.count
                    and field_state.buffer.dtype == record.format.name
                    and field_state.buffer.device == "cuda",
                    "sharded optimizer state tensor mismatch for " .. record.name .. " field " .. key)
                descriptor.fields[#descriptor.fields + 1] = { name = key, kind = "tensor" }
            elseif type(field) == "number" then
                descriptor.fields[#descriptor.fields + 1] = { name = key, kind = "scalar" }
            else
                error("unsupported sharded optimizer state field for " .. record.name .. ": " .. key, 0)
            end
        end
    end
    return descriptor
end

local function optimizer_group_metadata(saved, mapped)
    local membership, groups = {}, nil
    if saved.groups == nil then
        for _, record in ipairs(mapped) do membership[record.name] = 1 end
    else
        groups = {}
        layout.dense_length(saved.groups, "sharded optimizer groups", function(group)
            return type(group) == "table" and type(group.count) == "number" and group.count >= 0
                and group.count <= #mapped and group.count % 1 == 0 and type(group.settings) == "table"
                and type(group.uses_default_lr) == "boolean"
        end)
        local after = 0
        for index, group in ipairs(saved.groups) do
            local first = after + 1
            after = after + group.count
            assert(after <= #mapped, "sharded optimizer group counts do not match local parameters")
            for position = first, after do membership[mapped[position].name] = index end
            groups[index] = { settings = group.settings, uses_default_lr = group.uses_default_lr }
        end
        assert(after == #mapped, "sharded optimizer group counts do not match local parameters")
    end
    return { kind = saved.kind, settings = saved.settings, groups = groups }, membership
end

local function local_optimizer_descriptors(state, optimizer)
    local _, mapped = optimizer_records(state, optimizer)
    local saved = optimizer:state_dict()
    assert(type(saved) == "table" and type(saved.kind) == "string" and type(saved.settings) == "table",
        "invalid optimizer state")
    assert(layout.dense_length(saved.states, "sharded optimizer states", function(value)
        return value == false or type(value) == "table"
    end) == #mapped, "sharded optimizer state count does not match local parameters")
    local metadata, membership = optimizer_group_metadata(saved, mapped)
    local states_by_name = {}
    for index, record in ipairs(mapped) do
        states_by_name[record.name] = saved.states[index]
    end
    local descriptors, records = {}, {}
    for _, record in ipairs(trainable_records(state)) do
        local descriptor = describe_optimizer_state(record, states_by_name[record.name] or false)
        descriptors[#descriptors + 1] = descriptor
        records[#records + 1] = { name = record.name, total = record.total, part = record.part,
            dtype = record.format.name, group = membership[record.name] or 0, fields = descriptor.fields }
    end
    local schema = { metadata = metadata, records = records }
    return descriptors, schema, json.encode(schema)
end

local function validate_optimizer_schema(saved, local_schema, descriptors)
    assert(type(saved.records) == "table" and #saved.records == #descriptors,
        "sharded optimizer state schema mismatch")
    assert(json.encode(saved.metadata) == json.encode(local_schema.metadata),
        "sharded ranks disagree on optimizer kind, settings or group options")
    for index, descriptor in ipairs(descriptors) do
        local record = descriptor.record
        local root, current = saved.records[index], local_schema.records[index]
        assert(root.name == record.name and root.total == record.total and root.part == record.part
            and root.dtype == record.format.name, "sharded ranks disagree on optimizer parameter geometry")
        if record.count > 0 then
            assert(root.group == current.group, "sharded ranks disagree on optimizer group for " .. record.name)
            assert((#root.fields > 0) == (#current.fields > 0),
                "sharded ranks disagree on optimizer state presence for " .. record.name)
            assert(#root.fields == #current.fields, "sharded optimizer state field schema mismatch for " .. record.name)
            for field_index, field in ipairs(current.fields) do
                local expected = root.fields[field_index]
                assert(expected.name == field.name and expected.kind == field.kind,
                    "sharded optimizer state field schema mismatch for " .. record.name)
            end
        end
    end
end

function methods:global_optimizer_state_dict(optimizer)
    local state = state_for(self)
    guard(state.group)
    local group, comm = state.group, state.group.comm
    local ok, descriptors, local_schema, encoded = pcall(local_optimizer_descriptors, state, optimizer)
    local status = protocol.control(comm, { ok and 0 or 1 }, true)[0]
    if status ~= 0 then
        if not ok then error(descriptors, 0) end
        error("another rank has invalid sharded optimizer state arguments", 0)
    end
    local text = broadcast_text(group, group.rank == 0 and encoded or nil)
    local valid, schema = pcall(function()
        local root = json.decode(text)
        validate_optimizer_schema(root, local_schema, descriptors)
        return root.records
    end)
    local agreed = protocol.control(comm, { valid and 0 or 1 }, true)[0]
    if agreed ~= 0 then
        if not valid then error(schema, 0) end
        error("another rank has invalid sharded optimizer state arguments", 0)
    end
    local states, scalar_valid, scalar_error = {}, true, nil
    tape.no_grad(function()
        for index, descriptor in ipairs(descriptors) do
            local record = descriptor.record
            if #schema[index].fields == 0 then
                states[record.name] = false
            else
                local local_state = descriptor.state ~= false and descriptor.state or nil
                local copied = {}
                for _, field in ipairs(schema[index].fields) do
                    if field.kind == "scalar" then
                        local local_value = local_state and local_state[field.name] or 0
                        local global_value = broadcast_number(group, local_value)
                        if local_state then
                            local expected = local_state[field.name]
                            local same = type(expected) == "number" and expected == expected
                                and math.abs(expected - global_value) <=
                                (field.name == "step" and 0 or 1e-12 * math.max(1, math.abs(global_value)))
                            if not same then
                                scalar_valid = false
                                scalar_error = scalar_error or ("sharded optimizer scalar state mismatch for "
                                    .. record.name .. " field " .. field.name)
                            end
                        end
                        copied[field.name] = global_value
                    end
                end
                states[record.name] = copied
            end
        end
        local scalar_status = protocol.control(comm, { scalar_valid and 0 or 1 }, true)[0]
        if scalar_status ~= 0 then
            if not scalar_valid then error(scalar_error, 0) end
            error("another rank has invalid sharded optimizer state arguments", 0)
        end
        for index, descriptor in ipairs(descriptors) do
            local record = descriptor.record
            if #schema[index].fields > 0 then
                local local_state = descriptor.state ~= false and descriptor.state or nil
                for _, field in ipairs(schema[index].fields) do
                    if field.kind == "tensor" then
                        local value = local_state and local_state[field.name] or nil
                        states[record.name][field.name] = gather_optimizer_tensor(group, record, value)
                    end
                end
            end
        end
    end)
    local groups = local_schema.metadata.groups
    local membership = {}
    if groups then
        for _, entry in ipairs(groups) do entry.count = 0 end
    end
    for _, record in ipairs(schema) do
        if record.group > 0 then
            membership[record.name] = record.group
            if groups then groups[record.group].count = groups[record.group].count + 1 end
        end
    end
    return { format = 1, global = true, schema = state.schema, kind = local_schema.metadata.kind,
        settings = local_schema.metadata.settings, groups = groups, parameter_groups = membership, states = states }
end

local function local_optimizer_groups(saved, expected_records, mapped)
    local membership = saved.parameter_groups
    if membership == nil then return saved.groups end
    assert(type(membership) == "table", "invalid global sharded optimizer parameter groups")
    local groups
    if saved.groups ~= nil then
        groups = {}
        layout.dense_length(saved.groups, "global sharded optimizer groups", function(entry)
            return type(entry) == "table" and type(entry.settings) == "table"
                and type(entry.uses_default_lr) == "boolean"
        end)
        for index, entry in ipairs(saved.groups) do
            groups[index] = { count = 0, settings = entry.settings, uses_default_lr = entry.uses_default_lr }
        end
    end
    local present, selected_groups = {}, {}
    for _, record in ipairs(mapped) do present[record.name] = true end
    local group_count = groups and #groups or 1
    for name, index in pairs(membership) do
        local record = expected_records[name]
        assert(record and type(index) == "number" and index >= 1 and index <= group_count and index % 1 == 0,
            "invalid global sharded optimizer group for " .. tostring(name))
        if record.count > 0 then
            assert(present[name], "missing local optimizer parameter " .. name)
            selected_groups[name] = index
            if groups then groups[index].count = groups[index].count + 1 end
        end
    end
    for name in pairs(present) do
        assert(selected_groups[name], "unexpected local optimizer parameter " .. name)
    end
    return groups, selected_groups
end

function methods:prepare_load_optimizer_state_dict(optimizer, saved)
    local state = state_for(self)
    local group = state.group
    guard(group)
    assert(type(saved) == "table" and saved.format == 1 and saved.global == true,
        "global sharded optimizer state format mismatch")
    assert(saved.schema == state.schema, "global sharded optimizer state model schema mismatch")
    assert(type(saved.states) == "table" and type(saved.kind) == "string"
        and type(saved.settings) == "table", "invalid global sharded optimizer state")
    local expected_records = {}
    for _, record in ipairs(trainable_records(state)) do expected_records[record.name] = record end
    for name in pairs(saved.states) do
        assert(expected_records[name], "unexpected global sharded optimizer state: " .. tostring(name))
    end
    for name in pairs(expected_records) do
        assert(saved.states[name] ~= nil, "missing global sharded optimizer state: " .. tostring(name))
    end
    local parameters, mapped = optimizer_records(state, optimizer)
    local groups, membership = local_optimizer_groups(saved, expected_records, mapped)
    local local_states, names = {}, {}
    local named = membership ~= nil and groups ~= nil and #parameters > 0
    for index, record in ipairs(mapped) do
        local key = index
        if named then
            key = record.name
            names[parameters[index]] = key
        end
        local value = saved.states[record.name]
        if value == false then
            local_states[key] = false
        else
            assert(type(value) == "table", "invalid global sharded optimizer state for " .. record.name)
            local copied = {}
            for field, field_value in pairs(value) do
                local field_state = tensor.state(field_value)
                if field_state then
                    assert(#field_state.shape == 1 and field_state.shape[1] == record.total
                        and field_state.buffer.dtype == record.format.name,
                        "global sharded optimizer state tensor mismatch for " .. record.name
                            .. " field " .. tostring(field))
                    local offset = math.min(group.rank * record.part, record.total)
                    local count = math.min(record.part, record.total - offset)
                    assert(count == record.count, "sharded optimizer state geometry mismatch")
                    if count > 0 then
                        local flat = field_value:contiguous():reshape({ record.total })
                        copied[field] = flat:slice(1, offset + 1, offset + count):to("cuda")
                    else
                        copied[field] = blank(0, record.format.name)
                    end
                elseif type(field_value) == "number" then
                    copied[field] = field_value
                else
                    error("unsupported global sharded optimizer state field: " .. tostring(field), 0)
                end
            end
            local_states[key] = copied
        end
    end
    local data = { kind = saved.kind, settings = saved.settings, groups = groups, states = local_states }
    if named then
        assert(type(optimizer._checkpoint_optimizer) == "function",
            "grouped sharded checkpoints require a Snowmoon optimizer")
        data.parameter_groups = membership
        return optimizer:_checkpoint_optimizer(names):prepare_load_state_dict(data)
    end
    return optimizer:prepare_load_state_dict(data)
end

function methods:load_optimizer_state_dict(optimizer, saved)
    self:prepare_load_optimizer_state_dict(optimizer, saved)()
end

function methods:publish_global_checkpoint(path, optimizer, options)
    local state = state_for(self)
    guard(state.group)
    local group, comm = state.group, state.group.comm
    local valid, failure = true, nil
    local ok, err = pcall(function()
        assert(type(path) == "string" and path ~= "" and not path:find("\0", 1, true),
            "expected a global checkpoint path")
        assert(options == nil or type(options) == "table", "expected global checkpoint options")
        local active = options or {}
        for key, value in pairs(active) do
            assert(key == "overwrite" and type(value) == "boolean",
                "invalid global checkpoint option: " .. tostring(key))
        end
    end)
    if not ok then valid, failure = false, err end
    local agreed = protocol.control(comm, { valid and 0 or 1 }, true)[0]
    if agreed ~= 0 then
        if not valid then error(failure, 0) end
        error("another rank has invalid global checkpoint options", 0)
    end
    options = options or {}
    local model_state = self:global_state_dict()
    local optimizer_state = self:global_optimizer_state_dict(optimizer)
    local published, publish_error = true, nil
    if group.rank == 0 then
        published, publish_error = pcall(function()
            local destination = checkpoint_file.destination(path)
            if not options.overwrite then checkpoint_file.require_new(destination) end
            checkpoint_file.atomic_write(destination, function(file)
                codec.write(file, { model = model_state, optimizer = optimizer_state })
            end, options.overwrite == true, true)
        end)
    end
    agreed = protocol.control(comm, { published and 0 or 1 }, true)[0]
    if agreed ~= 0 then
        if not published then error(publish_error, 0) end
        error("another rank could not publish the global sharded checkpoint", 0)
    end
    return path
end

function methods:load_global_checkpoint(path, optimizer)
    local state = state_for(self)
    guard(state.group)
    local comm = state.group.comm
    local ready, apply_model, apply_optimizer = pcall(function()
        assert(type(path) == "string" and path ~= "" and not path:find("\0", 1, true),
            "expected a global checkpoint path")
        local saved = checkpoint_file.with_file(path, "rb", codec.read)
        assert(type(saved) == "table" and type(saved.model) == "table" and saved.model.global == true
            and saved.optimizer ~= nil, "global sharded checkpoint is missing global model or optimizer state")
        return self:prepare_load_state_dict(saved.model),
            self:prepare_load_optimizer_state_dict(optimizer, saved.optimizer)
    end)
    if protocol.control(comm, { ready and 0 or 1 }, true)[0] ~= 0 then
        if not ready then error(apply_model, 0) end
        error("another rank could not prepare the global sharded checkpoint", 0)
    end
    local applied, failure = pcall(function()
        apply_model()
        apply_optimizer()
    end)
    if protocol.control(comm, { applied and 0 or 1 }, true)[0] ~= 0 then
        local message = "global sharded checkpoint apply failed; restart from a fresh process"
        if not applied then message = message .. ": " .. tostring(failure) end
        error(message, 0)
    end
    return self
end

local function prepare_global(state, saved)
    guard(state.group)
    assert(saved.schema == state.schema and type(saved.tensors) == "table",
        "global sharded checkpoint model schema mismatch")
    local expected = {}
    for _, record in ipairs(state.records) do expected["parameter." .. record.name] = record end
    for name in pairs(state.buffers) do expected["buffer." .. name] = true end
    for name in pairs(saved.tensors) do
        assert(expected[name], "unexpected global sharded checkpoint tensor: " .. tostring(name))
    end
    local staged_records, staged_buffers = {}, {}
    local group = state.group
    for _, record in ipairs(state.records) do
        local key = "parameter." .. record.name
        local saved_value = assert(saved.tensors[key], "missing global sharded checkpoint tensor: " .. key)
        local source = assert(tensor.state(saved_value), "global sharded checkpoint tensor must be a tensor: " .. key)
        assert(source.buffer.dtype == record.format.name and layout.same_shape(source.shape, record.shape),
            "global sharded checkpoint tensor mismatch: " .. key)
        local offset = math.min(group.rank * record.part, record.total)
        local count = math.min(record.part, record.total - offset)
        assert(count == record.count, "sharded parameter geometry mismatch")
        if count > 0 then
            local flat = saved_value:contiguous():reshape({ record.total })
            staged_records[record] = flat:slice(1, offset + 1, offset + count):to("cuda")
        else
            staged_records[record] = blank(0, record.format.name)
        end
    end
    for name, value in pairs(state.buffers) do
        local key = "buffer." .. name
        local saved_value = assert(saved.tensors[key], "missing global sharded checkpoint tensor: " .. key)
        local source, target = assert(tensor.state(saved_value)), assert(tensor.state(value))
        assert(source.buffer.dtype == target.buffer.dtype and layout.same_shape(source.shape, target.shape),
            "global sharded checkpoint tensor mismatch: " .. key)
        staged_buffers[name] = saved_value:to(target.buffer.device)
    end
    return function()
        guard(state.group)
        tape.no_grad(function()
            for record, value in pairs(staged_records) do registry.copy_into(record.shard, value) end
            for name, value in pairs(staged_buffers) do registry.copy_into(state.buffers[name], value) end
            for _, parameter in ipairs(state.parameters) do rawset(parameter, "grad", nil) end
        end)
    end
end

function methods:prepare_load_state_dict(saved)
    local state = state_for(self)
    guard(state.group)
    assert(type(saved) == "table" and saved.format == 1, "sharded checkpoint format mismatch")
    if saved.global == true then return prepare_global(state, saved) end
    assert(saved.rank == state.group.rank and saved.size == state.group.size and saved.schema == state.schema
        and type(saved.tensors) == "table", "sharded checkpoint rank, world size, or model schema mismatch")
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
