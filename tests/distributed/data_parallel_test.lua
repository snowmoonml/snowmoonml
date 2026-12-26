-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local distributed = sm.distributed

local action = arg[1]
if action == "cpu" then
    check.fails("positive int32", function() distributed.init({ id = "", rank = 0, size = 0 }) end)
    check.fails("distributed rank", function() distributed.init({ id = "", rank = 2, size = 2 }) end)
    check.fails("rendezvous ID", function() distributed.init({ id = "bad", rank = 0, size = 2 }) end)
    print("PASS distributed argument checks without loading NCCL")
    return
end
assert(action == "cuda", "expected cpu, id or cuda")

local path, rank = arg[2], assert(tonumber(arg[3]))
local id
if rank == 0 then
    id = distributed.unique_id()
    local file = assert(io.open(path .. ".tmp", "wb"))
    assert(file:write(id))
    assert(file:close())
    assert(os.rename(path .. ".tmp", path))
else
    local file = assert(io.open(path, "rb"))
    id = assert(file:read("*a"))
    assert(file:close())
end
local group = distributed.init({ id = id, rank = rank, size = 2 })

local function make(values, shape, dtype, trainable)
    return sm.tensor(values, shape, { device = "cuda", dtype = dtype, requires_grad = trainable })
end

local function check_same(actual, reference, tolerance)
    assert(actual:dtype() == reference:dtype())
    check.tensor(actual, reference:shape(), reference:to_table({ flat = true }), tolerance)
end

local function odd_gradients()
    local model = sm.nn.Module(function() end)
    model:register_parameter("matrix", make({ 1, 2, 3, 4 }, { 2, 2 }, "float32", true))
    model:register_parameter("wide", make({ rank + 2 }, {}, "float64", true))
    model:register_parameter("unused", make({ 5 }, {}, "float32", true))
    model:register_parameter("empty", make({}, { 0 }, "float32", true))
    model:register_buffer("counter", make({ 17 + rank }, {}, "int64"))
    local replica = group:replicate(model)
    assert(model.counter:get() == 17 and model.counter:version() == 1)
    assert(model.wide:get() == 2 and model.wide:version() == 1)

    if rank == 0 then model.matrix.grad = make({ 2, 4, 6, 8 }, { 2, 2 }):transpose(1, 2) end
    model.wide.grad = make({ 2 + rank * 2 }, {}, "float64")
    model.empty.grad = make({}, { 0 })
    replica:sync_gradients()
    check.tensor(model.matrix.grad, { 2, 2 }, { 1, 3, 2, 4 })
    check.tensor(model.wide.grad, {}, { 3 })
    check.tensor(model.empty.grad, { 0 }, {})
    assert(model.unused.grad == nil)

    local previous = model.wide.grad
    if rank == 1 then model.matrix.grad = sm.zeros({ 2, 2 }) end
    check.fails(rank == 1 and "invalid distributed gradient: matrix" or "another rank", function()
        replica:sync_gradients()
    end)
    assert(model.wide.grad == previous)
end

local function incompatible_schema()
    local model = sm.nn.Module(function() end)
    model:register_parameter(rank == 0 and "left" or "right", make({ 9 + rank }, {}, "float32", true))
    check.fails("replicas disagree", function() group:replicate(model) end)
    assert(model:parameters()[1]:get() == 9 + rank)
end

local function network(seed)
    local first = sm.nn.Linear(2, 4, { device = "cuda", seed = seed })
    local second = sm.nn.Linear(4, 1, { device = "cuda", seed = seed + 1 })
    local model = sm.nn.Module(function(self, input)
        return self.second(sm.nn.gelu(self.first(input)))
    end)
    -- Reverse registration order on one rank. Names determine collective order.
    if seed ~= 42 then model:register_module("second", second) end
    model:register_module("first", first)
    if seed == 42 then model:register_module("second", second) end
    return model
end

local function multiple_buckets()
    local count = 4 * 1024 * 1024
    local model = sm.nn.Module(function() end)
    model:register_parameter("first", sm.zeros({ count }, { device = "cuda", requires_grad = true }))
    model:register_parameter("second", sm.zeros({ count }, { device = "cuda", requires_grad = true }))
    local replica = group:replicate(model)
    model.first.grad = sm.full({ count }, rank + 1, { device = "cuda" })
    model.second.grad = sm.full({ count }, rank * 2 + 4, { device = "cuda" })
    replica:sync_gradients()
    assert(model.first.grad:get(1) == 1.5 and model.first.grad:get(count) == 1.5)
    assert(model.second.grad:get(1) == 5 and model.second.grad:get(count) == 5)
end

local function train()
    local reference, model = network(42), network(rank + 42)
    local replica = group:replicate(model)
    local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.01, weight_decay = 0.05 })
    local baseline = sm.optim.AdamW(reference:parameters(), { lr = 0.01, weight_decay = 0.05 })
    local known = {}
    for name, value in reference:named_parameters() do known[name] = value end
    for name, value in model:named_parameters() do check_same(value, known[name]) end

    local side = sm.cuda.Stream()
    side:wait_stream(sm.cuda.default_stream())
    local start, stop = rank * 2 + 1, rank * 2 + 2
    side:scope(function()
        local input = make({ 0, 1, 1, -2, -1, 3, 2, 1 }, { 4, 2 })
        local output = make({ 1, -1, 0.5, 2 }, { 4, 1 })
        local shard_input, shard_output = input:slice(1, start, stop), output:slice(1, start, stop)
        for _ = 1, 5 do
            baseline:zero_grad()
            optimizer:zero_grad()
            sm.nn.mse_loss(reference(input), output):backward()
            sm.nn.mse_loss(model(shard_input), shard_output):backward()
            replica:sync_gradients()
            for name, value in model:named_parameters() do check_same(value.grad, known[name].grad, 3e-6) end
            baseline:step()
            optimizer:step()
            for name, value in model:named_parameters() do check_same(value, known[name], 3e-6) end
        end
    end)
    side:close()
    local baseline_slots, keys = {}, {}
    for name, value in reference:named_parameters() do keys[value] = name end
    for index, value in ipairs(baseline:parameters()) do baseline_slots[keys[value]] = index end
    for name, value in model:named_parameters() do keys[value] = name end
    local actual, expected = optimizer:state_dict().states, baseline:state_dict().states
    for index, value in ipairs(optimizer:parameters()) do
        local state = assert(expected[baseline_slots[keys[value]]])
        assert(actual[index].step == state.step and state.step == 5)
        check_same(actual[index].first, state.first, 3e-6)
        check_same(actual[index].second, state.second, 3e-6)
    end
end

local function uneven_supervision()
    local function linear(seed)
        local model = sm.nn.Module(function(self, input) return self.linear(input) end)
        model:register_module("linear", sm.nn.Linear(2, 1, { device = "cuda", seed = seed }))
        return model
    end
    local function parameter_map(model)
        local map = {}
        for name, value in model:named_parameters() do map[name] = value end
        return map
    end
    local function compare_parameters(reference, model, tolerance, label)
        local map = parameter_map(model)
        for name, value in reference:named_parameters() do
            check_same(map[name], value, tolerance, label .. " " .. name)
        end
    end
    local function compare_gradients(reference, model, tolerance, label)
        local map = parameter_map(model)
        for name, value in reference:named_parameters() do
            check_same(map[name].grad, value.grad, tolerance, label .. " gradient " .. name)
        end
    end
    local data = make({ 0.5, -1, 1.5, 0.25, -0.75, 2 }, { 3, 2 })
    local labels = make({ 0.25, -0.5, 1 }, { 3, 1 })
    local settings = { lr = 0.02, weight_decay = 0.05 }

    -- Uneven local supervision (2 + 1 samples) with global-denominator loss scaling.
    local reference, source = linear(77), linear(77 + rank)
    local replica = group:replicate(source)
    local baseline = sm.optim.AdamW(reference:parameters(), settings)
    local optimizer = sm.optim.AdamW(source:parameters(), settings)
    local ranges = { { 1, 2 }, { 3, 3 } }
    local first, last = ranges[rank + 1][1], ranges[rank + 1][2]
    local scale = 2 * (last - first + 1) / 3
    for _ = 1, 3 do
        baseline:zero_grad()
        optimizer:zero_grad()
        sm.nn.mse_loss(reference(data), labels):backward()
        local local_loss = sm.nn.mse_loss(source(data:slice(1, first, last)),
            labels:slice(1, first, last)) * scale
        local_loss:backward()
        replica:sync_gradients()
        compare_gradients(reference, source, 3e-6, "uneven supervision")
        baseline:step()
        optimizer:step()
        compare_parameters(reference, source, 3e-6, "uneven supervision")
    end

    -- One rank has zero active targets; both ranks still execute the same collectives.
    local reference0, source0 = linear(88), linear(88 + rank)
    local replica0 = group:replicate(source0)
    local baseline0 = sm.optim.AdamW(reference0:parameters(), settings)
    local optimizer0 = sm.optim.AdamW(source0:parameters(), settings)
    for _ = 1, 2 do
        baseline0:zero_grad()
        optimizer0:zero_grad()
        local ref_loss = sm.nn.mse_loss(reference0(data:slice(1, 1, 2)), labels:slice(1, 1, 2))
        ref_loss:backward()
        if rank == 0 then
            local local_loss = sm.nn.mse_loss(source0(data:slice(1, 1, 2)), labels:slice(1, 1, 2)) * 2
            local_loss:backward()
        end
        replica0:sync_gradients()
        compare_gradients(reference0, source0, 3e-6, "zero-active rank")
        baseline0:step()
        optimizer0:step()
        compare_parameters(reference0, source0, 3e-6, "zero-active rank")
    end

    -- An all-masked update is skipped by common agreement without changing state.
    optimizer0:zero_grad()
    local before = parameter_map(source0)
    local saved = {}
    for name, value in pairs(before) do saved[name] = value:detach():clone() end
    local steps = optimizer0:state_dict().states
    replica0:sync_gradients()
    for name, value in pairs(before) do
        assert(rawget(value, "grad") == nil, "all-masked sync must leave no gradient: " .. name)
    end
    optimizer0:step()
    for name, value in pairs(before) do check_same(value, saved[name], 0, "all-masked skip " .. name) end
    local after_steps = optimizer0:state_dict().states
    for index = 1, #steps do
        assert(after_steps[index].step == steps[index].step, "all-masked skip advanced optimizer")
    end
end

local ok, failure = xpcall(function()
    incompatible_schema()
    odd_gradients()
    multiple_buckets()
    uneven_supervision()
    train()
    require("tests.distributed.sharded_test")(group, rank, path)
end, debug.traceback)
if not ok then
    group:abort()
    error(failure, 0)
end
group:close()
check.fails("closed", function() group:replicate({}) end)
print(("PASS NCCL rank %d: model state, gradient edge cases, multiple buckets and five AdamW updates"):format(rank))
