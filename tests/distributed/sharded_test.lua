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
    failed_setup(group, rank)
    print(("PASS NCCL rank %d: sharded AdamW parity, restore, tied parameters, allocation recovery and live memory")
        :format(rank))
end
