-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local data_from = require("examples.tiny_gpt.shakespeare_data")
local training = require("examples.tiny_gpt.shakespeare_char_training")
local random = require("snowmoon.core.random")

local mode, device, root = assert(arg[1]), arg[2] or "cpu", assert(arg[3])
local data = data_from(root .. "/corpus.txt")
local config = { layers = 6, width = 8, heads = 2, context = 4, dropout = 0.2,
    matmul_precision = os.getenv("SNOWMOON_CHAR_MATMUL") }
local function make(microbatch)
    return training(data, config, device, 4, microbatch)
end

if mode == "optimizer-groups" then
    local sm = require("snowmoon")
    local reference, grouped = make(2), make(2)
    local decay, no_decay = unpack(grouped.optimizers)
    local optimizer = sm.optim.AdamW({
        { params = decay:parameters() },
        { params = no_decay:parameters(), weight_decay = 0 },
    }, { beta2 = 0.99, weight_decay = 0.1 })
    grouped.optimizers = { optimizer }
    for _ = 1, 4 do
        local loss, norm, rate = reference:update()
        local actual_loss, actual_norm, actual_rate = grouped:update()
        assert(loss == actual_loss and norm == actual_norm and rate == actual_rate, "grouped Shakespeare step diverged")
    end
    for i, parameter in ipairs(reference.parameters) do
        assert((parameter - grouped.parameters[i]):abs():max():get() == 0, "grouped Shakespeare parameter mismatch")
    end
    local states, offset = optimizer:state_dict().states, 0
    for _, separate in ipairs(reference.optimizers) do
        for _, expected in ipairs(separate:state_dict().states) do
            offset = offset + 1
            local actual = states[offset]
            assert(actual.step == expected.step)
            assert((expected.first - actual.first):abs():max():get() == 0, "grouped Shakespeare first moment mismatch")
            assert((expected.second - actual.second):abs():max():get() == 0, "grouped Shakespeare second moment mismatch")
        end
    end
    assert(offset == #states)
    print("PASS " .. device .. " six-layer Shakespeare matches the two-optimizer reference with grouped AdamW")
    return
end

if mode == "accumulation" then
    config.matmul_precision = "float32"
    config.dropout = 0
    local full, split = make(4), make(1)
    local a, an = full:update()
    local b, bn = split:update()
    assert(math.abs(a - b) <= 2e-6 and math.abs(an - bn) <= 2e-5, "accumulated objective or norm mismatch")
    for i, parameter in ipairs(full.parameters) do
        local actual = split.parameters[i]
        assert((parameter.grad - actual.grad):abs():max():get() <= 2e-6, "accumulated gradient mismatch")
        assert((parameter - actual):abs():max():get() <= 2e-7, "accumulated parameter mismatch")
    end
    for i, optimizer in ipairs(full.optimizers) do
        local expected, actual = optimizer:state_dict(), split.optimizers[i]:state_dict()
        for j, state in ipairs(expected.states) do
            assert(state.step == actual.states[j].step)
            assert((state.first - actual.states[j].first):abs():max():get() <= 2e-7, "first moment mismatch")
            assert((state.second - actual.states[j].second):abs():max():get() <= 1e-8, "second moment mismatch")
        end
    end
    print("PASS " .. device .. " Shakespeare-char microbatch equivalence with dropout disabled")
    return
end

local run = make(2)
local filename = root .. "/restart.chk"
local split, last = 2, 4
if device == "cpu" or arg[4] == "--schedule-boundary" then split, last = 98, 102 end
if mode == "resumed" then run:load(filename, last) end
local function print_batch(inputs, targets)
    for _, tensor in ipairs({ inputs, targets }) do
        local host = tensor:to("cpu"):reshape({ tensor:numel() })
        for i = 1, host:numel() do io.write(host:get(i), " ") end
    end
    io.write("\n")
end
local final = mode == "first" and split or last
for step = run.step + 1, final do
    if step > split then
        local probe = random(run.dropout_state())
        print(("dropout %d %.17g %.17g"):format(run.dropout_state(), probe(), probe()))
    end
    local loss, norm, lr = run:update(step > split and print_batch or nil)
    if step == 101 then assert(lr == 1e-3, "did not reach the cosine schedule") end
    if step > split then print(("%d %.17g %.17g %.17g"):format(step, loss, norm, lr)) end
end
local destination = mode == "first" and filename or root .. "/" .. mode .. ".chk"
run:save(destination)
local best = root .. "/best.chk"
if mode == "first" then
    assert(run:save_best(best, 0.2, 1))
elseif mode == "resumed" then
    assert(not run:save_best(best, 0.3, 1), "a worse validation overwrote the best checkpoint")
    local restored = make(2)
    restored:load(best, last)
    assert(restored.step == split, "best checkpoint did not survive the process restart")
    assert(run:save_best(best, 0.1, 1))
    restored:load(best, last)
    assert(restored.step == last and not run:save_best(best, 0.1, 1))
    local ok, problem = pcall(run.save_best, run, best, 0.01, 2)
    assert(not ok and problem:find("validation setup mismatch", 1, true))
end
if mode == "full" then
    local initialized = make(2)
    local initial_rng = initialized.dropout_state()
    initialized:init_from(destination)
    assert(initialized.step == 0 and initialized.position == 0 and initialized.dropout_state() == initial_rng)
    assert(initialized:validation(1) == run:validation(1), "weights-only initialization changed predictions")
    for _, optimizer in ipairs(initialized.optimizers) do
        for _, state in ipairs(optimizer:state_dict().states) do assert(state == false) end
    end
    local portable = root .. "/" .. mode .. ".safetensors"
    require("snowmoon").checkpoint.save_weights(portable, run.model, { overwrite = true })
    local imported = make(2)
    imported:init_from(portable)
    assert(imported:validation(1) == run:validation(1), "Safetensors initialization changed predictions")
    local restored = make(2)
    restored:load(destination, final)
    assert(restored.step == final and restored:validation(1) == run:validation(1),
        "checkpoint at the requested update must allow validation")
    if config.matmul_precision == "bfloat16" then
        config.matmul_precision = "float32"
        local incompatible = make(2)
        local ok, message = pcall(incompatible.load, incompatible, destination, final)
        assert(not ok and message:find("checkpoint recipe mismatch", 1, true), "checkpoint lost BF16 recipe identity")
    end
end
