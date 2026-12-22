-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local random = require("snowmoon.core.random")
local workload = require("benchmarks.dlrm.workload")

local mode, device, directory = arg[1], arg[2], arg[3]
assert(mode == "full" or mode == "first" or mode == "resumed", "expected full, first, or resumed")
assert(device == "cpu" or device == "cuda", "expected cpu or cuda")
assert(directory, "expected an output directory")

local split, total = 13, 32
local sizes = { 1, 257, 17, 64 }
local model = workload.model(device)
local parameters = model:parameters()
local optimizer = sm.optim.AdamW(parameters, workload.optimizer)
local draw, rng_state = random(1729)
local update = 0
local sampler = {}

function sampler:state_dict()
    return { recipe = "dlrm-variable-batch-v1", update = update, rng = rng_state() }
end

function sampler:prepare_load_state_dict(state)
    assert(state.recipe == "dlrm-variable-batch-v1" and state.update == split, "incompatible DLRM sampler checkpoint")
    local resumed_draw, resumed_state = random(state.rng)
    return function() update, draw, rng_state = state.update, resumed_draw, resumed_state end
end

local components = { optimizer = optimizer, sampler = sampler }
for i, parameter in ipairs(parameters) do components["weight." .. i] = parameter end

if mode == "resumed" then
    sm.checkpoint.load(directory .. "/first.chk", components)
    sm.checkpoint.save(directory .. "/loaded.chk", components)
end

local final = mode == "first" and split or total
while update < final do
    local step = update + 1
    local size = sizes[(step - 1) % #sizes + 1]
    local before = rng_state()
    local raw = workload.batch(size, draw, step % 3 ~= 0)
    local batch = workload.bind(raw, size, device)
    optimizer:zero_grad()
    local loss = workload.loss(model(batch), batch.labels)
    local value = loss:get()
    assert(value >= 0 and value < math.huge, "non-finite DLRM loss")
    loss:backward()
    optimizer:step()
    update = step
    if step > split then
        print(("%d %d %d %d %a"):format(update, size, before, rng_state(), value))
        for _, ids in ipairs(raw.ids) do print(table.concat(ids, ",")) end
    end
end

sm.checkpoint.save(directory .. "/" .. mode .. ".chk", components)
