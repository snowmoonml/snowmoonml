-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local speech_checkpoint = require("examples.asr.asr_checkpoint")
local training_checkpoint = require("examples.training_checkpoint")
local TinyGPT = require("examples.tiny_gpt.tiny_gpt_model")
local shakespeare = require("examples.tiny_gpt.shakespeare_data")
local device = arg[1] or "cpu"

local path = os.tmpname()
local corpus = os.tmpname()
local function on_device(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype })
end

local function module_state()
    local function model()
        local weight = on_device({ 1, 2 }, { 2 }):requires_grad_()
        local child = sm.nn.Module(function(self) return self.weight:sum() end)
            :register_parameter("weight", weight)
            :register_parameter("tied_weight", weight)
        local module = sm.nn.Module(function(self) return self.child() end)
            :register_module("child", child)
            :register_module("shared", child)
            :register_parameter("other", on_device({ 3, 4 }, { 2 }):requires_grad_())
            :register_buffer("running", on_device({ 1, 2, 3, 4 }, { 2, 2 }):transpose(1, 2))
            :register_buffer("ids", on_device({ 2 }, { 1 }, "int64"), { persistent = false })
            :register_buffer("counter", on_device({ 2LL, 9007199254740993LL }, { 2 }, "int64"):slice(1, 2, 2))
        return module, weight
    end

    local source, weight = model()
    local optimizer = sm.optim.SGD(source:parameters(), { lr = 0.25 })
    local snapshot, view = source:state_dict(), source:state_view()
    assert(snapshot.ids == nil and view.ids == nil and snapshot["child.tied_weight"] == nil
        and snapshot["shared.weight"] == nil and snapshot.counter:get(1) == 9007199254740993LL)
    assert(not snapshot["child.weight"]:requires_grad() and not view["child.weight"]:requires_grad())
    source():backward()
    optimizer:step()
    check.tensor(snapshot["child.weight"], { 2 }, { 1, 2 })
    check.tensor(view["child.weight"], { 2 }, { 0.75, 1.75 })

    local damaged = source:state_dict()
    damaged["child.weight"] = on_device({ 0 }, { 1 }, "int32")
    damaged.running = nil
    damaged.extra = on_device({}, { 0 })
    damaged.other = on_device({ 0, 0 }, { 2 })
    local ok, message = pcall(source.load_state_dict, source, damaged)
    assert(not ok)
    for _, failure in ipairs({ "child.weight: shape mismatch", "child.weight: dtype mismatch", "missing running",
        "unexpected extra" }) do
        assert(message:find(failure, 1, true), message)
    end
    check.tensor(source.other, { 2 }, { 3, 4 })
    check.tensor(weight, { 2 }, { 0.75, 1.75 })

    local swapped = source:state_view()
    swapped.other, swapped["child.weight"] = swapped["child.weight"], swapped.other
    source:load_state_dict(swapped)
    check.tensor(weight, { 2 }, { 3, 4 })
    check.tensor(source.other, { 2 }, { 0.75, 1.75 })
    assert(source.child.weight == weight and optimizer:parameters()[2] == weight and weight:requires_grad())

    sm.checkpoint.save(path, { model = source, optimizer = optimizer }, { overwrite = true })
    local target, target_weight = model()
    local target_optimizer = sm.optim.SGD(target:parameters(), { lr = 0.25 })
    target.ids:copy_(on_device({ 7 }, { 1 }, "int64"))
    target.counter:copy_(on_device({ 0 }, { 1 }, "int64"))
    target.running:mul_(0)
    sm.checkpoint.load(path, { model = target, optimizer = target_optimizer })
    assert(target.child.weight == target_weight and target_optimizer:parameters()[2] == target_weight)
    check.tensor(target_weight, { 2 }, { 3, 4 })
    check.tensor(target.other, { 2 }, { 0.75, 1.75 })
    check.tensor(target.running, { 2, 2 }, { 1, 3, 2, 4 })
    assert(target.ids:get(1) == 7 and target.counter:get(1) == 9007199254740993LL)

    local overlapping = sm.nn.Module(function() end)
        :register_parameter("weight", weight)
        :register_buffer("view", weight:detach())
    check.fails("module state tensors share storage: weight and view", function() overlapping:state_dict() end)
    check.fails("checkpoint tensor components share storage", function()
        sm.checkpoint.save(path, { model = source, weight = weight }, { overwrite = true })
    end)
    check.fails("checkpoint tensor components share storage", function()
        sm.checkpoint.load(path, { model = source, alias = source })
    end)
end

local function module_save_memory()
    local options = { device = device }
    local model = sm.nn.Module(function() end)
        :register_parameter("first", sm.ones({ 1024, 1024 }, options))
        :register_parameter("second", sm.zeros({ 1024, 1024 }, options))
    local before = device == "cuda" and sm.memory.stats()
    local _, allocations = check.allocations(sm.checkpoint.save, path, { model = model }, { overwrite = true })
    if before then
        local after = sm.memory.stats()
        assert(after.allocated_bytes == before.allocated_bytes and after.peak_allocated_bytes == before.peak_allocated_bytes)
        assert(after.cache_hits == before.cache_hits and after.device_allocations == before.device_allocations)
        assert(allocations == 2, "expected one host allocation per CUDA tensor")
        print(("PASS CUDA module save allocates no device tensors | live %d bytes, peak %d bytes")
            :format(after.allocated_bytes, after.peak_allocated_bytes))
    else
        assert(allocations == 0, "checkpoint save copied contiguous CPU state tensors")
    end
end

local function named_optimizer()
    local function fresh(reverse, moved)
        local model = sm.nn.Module(function() end)
        local first, second, head = on_device({ 1, 2 }, { 2 }):requires_grad_(),
            on_device({ 3, 4 }, { 2 }):requires_grad_(), on_device({ 5, 6 }, { 2 }):requires_grad_()
        if reverse then model:register_parameter("second", second):register_parameter("first", first)
        else model:register_parameter("first", first):register_parameter("second", second) end
        model:register_parameter("head", head)
        local backbone = reverse and { second, first } or { first, second }
        local optimizer = sm.optim.AdamW({
            { params = moved and { first, head } or backbone },
            { params = { moved and second or head }, weight_decay = 0 },
        }, { lr = 0.01 })
        return model, optimizer
    end

    local source, optimizer = fresh()
    local loss = (source.first * 2 + source.second * 5 + source.head * 7):sum()
    loss:backward()
    optimizer:step()
    local expected = optimizer:state_dict().states
    assert(expected[1].first:get(1) ~= expected[2].first:get(1))
    sm.checkpoint.save(path, { model = source, optimizer = optimizer }, { overwrite = true })

    local reordered, target = fresh(true)
    sm.checkpoint.load(path, { model = reordered, optimizer = target })
    local moments = target:state_dict().states
    for slot, original in ipairs({ 2, 1, 3 }) do
        assert(moments[slot].step == 1)
        for _, name in ipairs({ "first", "second" }) do
            for i = 1, 2 do assert(moments[slot][name]:get(i) == expected[original][name]:get(i)) end
        end
    end

    local moved, fresh_optimizer = fresh(false, true)
    check.fails("optimizer group mismatch for model.second", function()
        sm.checkpoint.load(path, { model = moved, optimizer = fresh_optimizer })
    end)
    check.tensor(moved.second, { 2 }, { 3, 4 })
    assert(fresh_optimizer:state_dict().states[1] == false)
    if device == "cpu" then
        local _, allocations = check.allocations(sm.checkpoint.load_weights, path, moved)
        assert(allocations == 3, "weight load allocated optimizer tensors")
    else
        sm.checkpoint.load_weights(path, moved)
    end
    check.tensor(moved.second, { 2 }, { source.second:get(1), source.second:get(2) }, 0)
    assert(fresh_optimizer:state_dict().states[1] == false)
    check.fails("missing checkpoint component unknown", function()
        sm.checkpoint.load_weights(path, moved, { component = "unknown" })
    end)
    sm.checkpoint.save(path, { alternate = source }, { overwrite = true })
    assert(sm.checkpoint.load_weights(path, moved, { component = "alternate" }) == moved)
    local file = assert(io.open(path, "ab"))
    assert(file:write("x") and file:close())
    check.fails("trailing checkpoint data", function()
        sm.checkpoint.load_weights(path, moved, { component = "alternate" })
    end)
    print("PASS " .. device .. " checkpoint moments follow parameter names, reject group changes, and support weights-only load")
end

local function restore()
    local source = on_device({ 1, 2, 3, 4 }, { 1, 4 })
    speech_checkpoint.save(path, { source })
    local wrong_shape = on_device({ 0, 0, 0, 0 }, { 2, 2 })
    check.fails("shape mismatch", function() speech_checkpoint.load(path, { wrong_shape }) end)
    check.tensor(wrong_shape, { 2, 2 }, { 0, 0, 0, 0 })

    local damaged = on_device({ 0 / 0, math.huge, 0, 0 }, { 1, 4 })
    speech_checkpoint.load(path, { damaged })
    check.tensor(damaged, { 1, 4 }, { 1, 2, 3, 4 })

    local identity_source = on_device({ 1, 2, 3, 4 }, { 1, 4 })
    local identity_target = on_device({ 0, 0, 0, 0 }, { 1, 4 })
    local identity = { model = "asr-conv-ctc-v1", cache = "cache-abc", batch_size = 8, seed = 10213, lr = 0.001 }
    speech_checkpoint.save_identity(path, { identity_source }, nil, 7, identity)
    assert(speech_checkpoint.load_identity(path, { identity_target }, nil, function(saved)
        assert(saved.cache == identity.cache and saved.model == identity.model)
    end) == 7)
    check.tensor(identity_target, { 1, 4 }, { 1, 2, 3, 4 })
    local identity_target2 = on_device({ 9, 9, 9, 9 }, { 1, 4 })
    check.fails("ASR training cache identity mismatch", function()
        speech_checkpoint.load_identity(path, { identity_target2 }, nil, function(saved)
            assert(saved.cache == "different", "ASR training cache identity mismatch")
        end)
    end)
    check.tensor(identity_target2, { 1, 4 }, { 9, 9, 9, 9 })
    check.fails("checkpoint tensor shape or dtype mismatch", function()
        speech_checkpoint.load_identity(path, { wrong_shape }, nil, function() end)
    end)
    assert(speech_checkpoint.load(path, { identity_target2 }) == 7)
    check.tensor(identity_target2, { 1, 4 }, { 1, 2, 3, 4 })
    speech_checkpoint.save(path, { source })
    check.fails("legacy ASR checkpoint has no training identity", function()
        speech_checkpoint.load_identity(path, { identity_target2 }, nil, function() end)
    end)
    local fingerprint_path = os.tmpname()
    local file = assert(io.open(fingerprint_path, "wb"))
    assert(file:write("librispeech cache bytes") and file:close())
    local first_fingerprint = require("examples.asr.librispeech_data").fingerprint(fingerprint_path)
    assert(first_fingerprint:find("^librispeech%-cache%-v1:") ~= nil)
    os.remove(fingerprint_path)

    speech_checkpoint.save(path, { source, source })
    local first = on_device({ 9, 9, 9, 9 }, { 1, 4 })
    check.fails("shape mismatch", function() speech_checkpoint.load(path, { first, wrong_shape }) end)
    check.tensor(first, { 1, 4 }, { 9, 9, 9, 9 })

    local data = on_device({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, "bfloat16")
    local view = data:transpose(1, 2)
    view:copy_(data:reshape({ 3, 2 }))
    check.tensor(view:to("cpu"), { 3, 2 }, { 1, 2, 3, 4, 5, 6 })
    assert(data:version() == 1 and view:version() == 1)
end

local function run(model, optimizer, data, first, last)
    local batches = data:batches("train", 2, 3, 9137, device, first)
    local losses = {}
    for step = first + 1, last do
        local inputs, targets = batches()
        optimizer:zero_grad()
        local loss = sm.nn.cross_entropy(model(inputs):reshape({ 6, data.vocabulary }), targets:reshape({ 6 }))
        losses[step] = loss:get()
        loss:backward()
        optimizer:step()
    end
    return losses
end

local function same_tensor(a, b)
    local left, right = a:to("cpu"):reshape({ a:numel() }), b:to("cpu"):reshape({ b:numel() })
    local tolerance = device == "cpu" and 0 or 2e-6
    for i = 1, left:numel() do assert(math.abs(left:get(i) - right:get(i)) <= tolerance, "resume tensor mismatch") end
end

local function resume()
    local file = assert(io.open(corpus, "wb"))
    assert(file:write(string.rep("abcabcaabbc", 18)))
    assert(file:close())
    local data = shakespeare(corpus)
    local function fresh()
        local model = TinyGPT(data.vocabulary, 3, 4, 2, device)
        return model, sm.optim.AdamW(model:parameters(), { lr = 0.003 })
    end
    local baseline, baseline_opt = fresh()
    local losses = run(baseline, baseline_opt, data, 0, 7)
    local before, before_opt = fresh()
    run(before, before_opt, data, 0, 3)
    training_checkpoint.save(path, before:parameters(), before_opt, 3)
    local after, after_opt = fresh()
    local step = training_checkpoint.load(path, after:parameters(), after_opt)
    assert(step == 3)
    local replayed = run(after, after_opt, data, step, 7)
    for i = 4, 7 do
        assert(math.abs(losses[i] - replayed[i]) <= (device == "cpu" and 0 or 2e-6), "resume loss mismatch")
    end
    local expected, actual = baseline_opt:state_dict().states, after_opt:state_dict().states
    local actual_parameters = after:parameters()
    for i, parameter in ipairs(baseline:parameters()) do
        same_tensor(actual_parameters[i], parameter)
        assert(actual[i].step == expected[i].step and actual[i].step == 7)
        same_tensor(actual[i].first, expected[i].first)
        same_tensor(actual[i].second, expected[i].second)
    end
end

local ok, problem = pcall(function()
    module_save_memory()
    module_state()
    named_optimizer()
    restore()
    resume()
end)
os.remove(path)
os.remove(corpus)
assert(ok, problem)
print("PASS " .. device .. " module snapshots, live state, strict loading, and Tiny GPT resume parity")
