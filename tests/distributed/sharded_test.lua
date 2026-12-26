-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function model(seed)
    local network = sm.nn.Module(function(self, input)
        return self.output(sm.nn.gelu(self.hidden(input))) + self.offset
    end)
    network:register_module("hidden", sm.nn.Linear(3, 5, { seed = seed, device = "cuda" }))
    network:register_module("output", sm.nn.Linear(5, 1, { seed = seed + 1, device = "cuda" }))
    network:register_parameter("unused", sm.ones({ 3 }, { device = "cuda", requires_grad = true }))
    network:register_parameter("offset", sm.full({}, seed / 100, { device = "cuda" }))
    network:register_buffer("updates", sm.zeros({}, { device = "cuda", dtype = "int32" }))
    return network
end

local function criterion(network, input, labels)
    return sm.nn.mse_loss(network(input), labels)
end

local function compare(shards, optimizer, reference, baseline, rank)
    local weights, order, global = {}, {}, {}
    for name, value in reference:named_parameters() do
        weights[name], order[value] = value, name
    end
    for index, value in ipairs(baseline:parameters()) do global[order[value]] = index end
    local actual, expected = optimizer:state_dict().states, baseline:state_dict().states
    local index = 0
    for name, value in shards:named_parameters() do
        index = index + 1
        local full = weights[name]
        local n = math.ceil(full:numel() / 2)
        local first, last = rank * n + 1, math.min(full:numel(), (rank + 1) * n)
        local function same(shard, dense)
            local flat = dense:to_table({ flat = true })
            local slice = {}
            for position = first, last do slice[#slice + 1] = flat[position] end
            check.tensor(shard, { last - first + 1 }, slice, 4e-6)
        end
        same(value, full)
        if full.grad then same(value.grad, full.grad) else assert(value.grad == nil) end
        local state = expected[global[name]]
        if state then
            assert(actual[index].step == state.step)
            same(actual[index].first, state.first)
            same(actual[index].second, state.second)
        else
            assert(actual[index] == false)
        end
    end
    assert(index == #optimizer:parameters())
end

local function train(group, rank, path)
    local seed = 13
    local reference, source = model(seed), model(seed + rank)
    local shards = group:shard(source)
    check.fails("inside a sharded model call", function() source:parameters() end)
    check.fails("cannot add members", function() source:register_buffer("new", sm.zeros({})) end)
    local settings = { lr = 0.015, weight_decay = 0.1 }
    local optimizer = sm.optim.AdamW(shards:parameters(), settings)
    local baseline = sm.optim.AdamW(reference:parameters(), settings)
    local data = sm.tensor({ 1, 0, 2, 0, -1, 3, 2, 1, -2, -2, 3, -1 }, { 4, 3 }, { device = "cuda" })
    local labels = sm.tensor({ -1, 2, 1, 0 }, { 4, 1 }, { device = "cuda" })
    local first, last = rank * 2 + 1, rank * 2 + 2

    local function step(shard, optim, accumulate)
        baseline:zero_grad()
        optim:zero_grad()
        criterion(reference, data, labels):backward()
        if accumulate then
            for i = first, last do
                local function half_loss(network)
                    return criterion(network, data:slice(1, i, i), labels:slice(1, i, i)) * 0.5
                end
                assert(not shard:backward(half_loss):requires_grad())
            end
        else
            shard:backward(criterion, data:slice(1, first, last), labels:slice(1, first, last))
        end
        baseline:step()
        optim:step()
        compare(shard, optim, reference, baseline, rank)
    end

    step(shards, optimizer, false)
    step(shards, optimizer, true)
    local before = optimizer:parameters()[1].grad
    check.fails(rank == 0 and "intentional local failure" or "failed its loss callback", function()
        shards:backward(function(network)
            if rank == 0 then error("intentional local failure") end
            return criterion(network, data, labels)
        end)
    end)
    assert(optimizer:parameters()[1].grad == before)

    source.updates:set_(5)
    local checkpoint = path .. "-sharded-" .. rank .. ".chk"
    sm.checkpoint.save(checkpoint, { model = shards, optimizer = optimizer })
    local replacement = model(seed + 100 + rank)
    local restored = group:shard(replacement)
    local new_optimizer = sm.optim.AdamW(restored:parameters(), settings)
    local wrong_rank = shards:state_dict()
    wrong_rank.rank = 1 - rank
    check.fails("checkpoint rank", function() restored:load_state_dict(wrong_rank) end)
    sm.checkpoint.load(checkpoint, { model = restored, optimizer = new_optimizer })
    assert(replacement.updates:get() == 5)
    step(restored, new_optimizer, false)
    local actual = restored:evaluate(function(network, x) return network(x) end, data)
    check.tensor(actual, { 4, 1 }, reference(data):to_table({ flat = true }), 4e-6)

    local global = restored:global_state_dict()
    assert(global.format == 1 and global.global == true and global.schema ~= nil)
    local global_replacement = model(seed + 250 + rank)
    local global_loaded = group:shard(global_replacement)
    global_loaded:load_state_dict(global)
    assert(global_replacement.updates:get() == 5)
    local global_actual = global_loaded:evaluate(function(network, x) return network(x) end, data)
    check.tensor(global_actual, { 4, 1 }, reference(data):to_table({ flat = true }), 4e-6)

    local global_optimizer = restored:global_optimizer_state_dict(new_optimizer)
    assert(global_optimizer.format == 1 and global_optimizer.global == true
        and global_optimizer.kind == "AdamW" and global_optimizer.schema == global.schema)
    local fresh_optimizer = sm.optim.AdamW(global_loaded:parameters(), settings)
    global_loaded:load_optimizer_state_dict(fresh_optimizer, global_optimizer)
    local actual_states, expected_states = fresh_optimizer:state_dict().states, new_optimizer:state_dict().states
    for index = 1, #expected_states do
        local actual_state, expected_state = actual_states[index], expected_states[index]
        if expected_state == false then
            assert(actual_state == false)
        else
            assert(actual_state and actual_state.step == expected_state.step)
            check.tensor(actual_state.first, expected_state.first:shape(),
                expected_state.first:to_table({ flat = true }), 0)
            check.tensor(actual_state.second, expected_state.second:shape(),
                expected_state.second:to_table({ flat = true }), 0)
        end
    end
    check.fails("global sharded optimizer state format mismatch", function()
        global_loaded:load_optimizer_state_dict(fresh_optimizer, { format = 2 })
    end)

    local published_path = path .. "-published.chk"
    restored:publish_global_checkpoint(published_path, new_optimizer, { overwrite = true })
    local published_replacement = model(seed + 275 + rank)
    local published_shard = group:shard(published_replacement)
    local published_optimizer = sm.optim.AdamW(published_shard:parameters(), settings)
    local before_rejected = published_shard:state_dict()
    local wrong_settings = rank == 0 and { lr = settings.lr * 2, weight_decay = settings.weight_decay } or settings
    local wrong_optimizer = sm.optim.AdamW(published_shard:parameters(), wrong_settings)
    check.fails(rank == 0 and "optimizer setting mismatch: lr"
        or "another rank could not prepare the global sharded checkpoint", function()
        published_shard:load_global_checkpoint(published_path, wrong_optimizer)
    end)
    local after_rejected = published_shard:state_dict()
    for name, value in pairs(before_rejected.tensors) do
        check.tensor(after_rejected.tensors[name], value:shape(), value:to_table({ flat = true }), 0)
    end
    for _, value in ipairs(wrong_optimizer:state_dict().states) do assert(value == false) end
    published_shard:load_global_checkpoint(published_path, published_optimizer)
    assert(published_replacement.updates:get() == 5)
    local published_actual = published_shard:evaluate(function(network, x) return network(x) end, data)
    check.tensor(published_actual, { 4, 1 }, reference(data):to_table({ flat = true }), 4e-6)
    local published_states, source_states = published_optimizer:state_dict().states,
        new_optimizer:state_dict().states
    for index = 1, #source_states do
        local actual_state, expected_state = published_states[index], source_states[index]
        if expected_state == false then
            assert(actual_state == false)
        else
            assert(actual_state and actual_state.step == expected_state.step)
            check.tensor(actual_state.first, expected_state.first:shape(),
                expected_state.first:to_table({ flat = true }), 0)
            check.tensor(actual_state.second, expected_state.second:shape(),
                expected_state.second:to_table({ flat = true }), 0)
        end
    end
    check.fails("invalid global checkpoint option", function()
        restored:publish_global_checkpoint(published_path, new_optimizer, { overwrite = "yes" })
    end)

    local global_path = path .. "-global-" .. rank .. ".chk"
    local file_replacement = model(seed + 300 + rank)
    local file_loaded = group:shard(file_replacement)
    local writer = {
        state_dict = function() return restored:global_state_dict() end,
        prepare_load_state_dict = function(_, saved) return file_loaded:prepare_load_state_dict(saved) end,
    }
    sm.checkpoint.save(global_path, { model = writer })
    local file_optimizer = sm.optim.AdamW(file_loaded:parameters(), settings)
    sm.checkpoint.load(global_path, { model = writer })
    local file_actual = file_loaded:evaluate(function(network, x) return network(x) end, data)
    check.tensor(file_actual, { 4, 1 }, reference(data):to_table({ flat = true }), 4e-6)
    assert(file_replacement.updates:get() == 5 and #file_optimizer:parameters() > 0)

    step(global_loaded, fresh_optimizer, false)
    local after_optimizer = global_loaded:evaluate(function(network, x) return network(x) end, data)
    check.tensor(after_optimizer, { 4, 1 }, reference(data):to_table({ flat = true }), 4e-6)
end

local function conditional(group, rank)
    local model = sm.nn.Module(function(self) return self.weight + self.alias end)
    local weight = sm.full({}, 3, { device = "cuda", dtype = "float64", requires_grad = true })
    model:register_parameter("weight", weight):register_parameter("alias", weight)
    local shard = group:shard(model)
    local optimizer = sm.optim.SGD(shard:parameters(), { lr = 0.125 })
    local loss = shard:backward(function(network)
        if rank == 0 then return sm.zeros({}, { device = "cuda", dtype = "float64" }) end
        return network()
    end)
    assert(loss:get() == (rank == 0 and 0 or 6))
    if rank == 0 then check.tensor(optimizer:parameters()[1].grad, { 1 }, { 1 })
    else assert(#optimizer:parameters() == 0) end
    optimizer:step()
    assert(shard:evaluate(function(network) return network() end):get() == 5.75)
end

local function grouped_topology_checkpoint(group, rank, path)
    local function network()
        local model = sm.nn.Module(function() end)
        model:register_parameter("small", sm.ones({ 1 }, { device = "cuda", requires_grad = true }))
        model:register_parameter("large", sm.full({ 5 }, 2, { device = "cuda", requires_grad = true }))
        return model
    end
    local function optimizer(model, swap, second_lr)
        local named = {}
        for name, value in model:named_parameters() do named[name] = value end
        local first = named.small and { named.small } or {}
        local second = { named.large }
        if swap then first, second = second, first end
        return sm.optim.AdamW({ { params = first, lr = 0.01 },
            { params = second, lr = second_lr or 0.05 } }, { weight_decay = 0.1 })
    end
    local function update(optim, value)
        for _, parameter in ipairs(optim:parameters()) do
            parameter.grad = sm.full(parameter:shape(), value, { device = "cuda" })
        end
        optim:step()
    end
    local shard = group:shard(network())
    local optim = optimizer(shard)
    check.fails(rank == 0 and "another rank" or "disagree on optimizer group for large", function()
        shard:global_optimizer_state_dict(optimizer(shard, rank == 1))
    end)
    check.fails(rank == 0 and "another rank" or "disagree on optimizer kind, settings or group options", function()
        shard:global_optimizer_state_dict(optimizer(shard, false, rank == 1 and 0.07 or nil))
    end)
    update(optim, 0.25)
    local snapshot = shard:global_optimizer_state_dict(optim)
    assert(snapshot.parameter_groups.small == 1 and snapshot.parameter_groups.large == 2)
    assert(snapshot.groups[1].count == 1 and snapshot.groups[2].count == 1)
    local same_size = optimizer(shard)
    shard:load_optimizer_state_dict(same_size, snapshot)
    assert(same_size:state_dict().groups[1].count == (rank == 0 and 1 or 0))
    local checkpoint = path .. "-grouped-global.chk"
    shard:publish_global_checkpoint(checkpoint, optim)
    if rank == 0 then
        local distributed = sm.distributed
        local one = distributed.init({ id = distributed.unique_id(), rank = 0, size = 1 })
        local reshaped = one:shard(network())
        local resumed = optimizer(reshaped)
        reshaped:load_global_checkpoint(checkpoint, resumed)
        check.fails("optimizer group mismatch", function()
            reshaped:load_global_checkpoint(checkpoint, optimizer(reshaped, true))
        end)
        local baseline = optimizer(network())
        update(baseline, 0.25)
        update(baseline, -0.125)
        update(resumed, -0.125)
        local expected = baseline:state_dict().states
        local actual = resumed:state_dict().states
        local params = baseline:parameters()
        for index, parameter in ipairs(resumed:parameters()) do
            local other = params[index]
            check.tensor(parameter, other:shape(), other:to_table({ flat = true }), 1e-7)
            assert(actual[index].step == expected[index].step and actual[index].step == 2)
            for _, field in ipairs({ "first", "second" }) do
                local moment = expected[index][field]
                check.tensor(actual[index][field], moment:shape(), moment:to_table({ flat = true }), 1e-7)
            end
        end
        one:close()
        assert(os.remove(checkpoint))
    end
end

local function failed_setup(group, rank)
    local tensor = require("snowmoon.core.tensor")
    local model = sm.nn.Module(function(self) return self.weight:sum() end)
    model:register_parameter("weight", sm.ones({ 74 }, { device = "cuda", requires_grad = true }))
    local empty = tensor.empty
    tensor.empty = function(shape, device, format, ...)
        if rank == 1 and shape[1] == 37 and device == "cuda" and format == "float32" then
            error("intentional shard allocation failure")
        end
        return empty(shape, device, format, ...)
    end
    local ok, message = pcall(group.shard, group, model)
    tensor.empty = empty
    assert(not ok and message:find(rank == 1 and "intentional shard allocation failure"
        or "another rank could not allocate", 1, true), tostring(message))
    assert(model.weight:numel() == 74)
    local shard = group:shard(model)
    assert(shard:parameters()[1]:numel() == 37)
end

local function steady_memory(group, rank)
    local function live()
        sm.cuda.synchronize()
        -- Clear weak tensor-layout entries, autograd nodes and pointer finalizers.
        for _ = 1, 4 do sm.memory.scope(function() end) end
        return sm.memory.stats().requested_bytes
    end
    local function expect(actual, bytes, label)
        assert(actual == bytes, ("%s: expected %d live bytes, measured %d"):format(label, bytes, actual))
    end
    local count, baseline = 1024 * 1024, live()
    local model = sm.nn.Module(function(self) return self.weight:sum() end)
    model:register_parameter("weight", sm.ones({ count }, { device = "cuda", requires_grad = true }))
    local original = setmetatable({ model.weight }, { __mode = "v" })
    local shard = group:shard(model)
    local parameter = shard:parameters()[1]
    local bytes = count * 4 / 2
    assert(parameter:numel() == count / 2)
    expect(live() - baseline, bytes, "rank-local parameter shard")
    assert(original[1] == nil, "the original full parameter is still reachable")
    local optimizer = sm.optim.AdamW(shard:parameters())
    shard:backward(function(network) return network() end)
    expect(live() - baseline, bytes * 2, "rank-local weights and gradients")
    optimizer:step()
    expect(live() - baseline, bytes * 4, "rank-local weights, gradients and AdamW moments")
    optimizer:zero_grad()
    expect(live() - baseline, bytes * 3, "rank-local weights and AdamW moments")
    print(("Rank %d sharded steady state: %d bytes weights, %d gradients, %d moments"):format(rank, bytes, bytes, bytes * 2))
end

return function(group, rank, path)
    steady_memory(group, rank)
    train(group, rank, path)
    conditional(group, rank)
    grouped_topology_checkpoint(group, rank, path)
    failed_setup(group, rank)
    print(("PASS NCCL rank %d: sharded AdamW parity, global model/optimizer publish and resharding, tied parameters, allocation recovery and live memory")
        :format(rank))
end
