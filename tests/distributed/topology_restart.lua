-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local files = require("snowmoon.core.checkpoint_file")

local device, rendezvous, rank, size = arg[1], arg[2], tonumber(arg[3]), tonumber(arg[4])
local phase = assert(os.getenv("SNOWMOON_TOPOLOGY_PHASE"))
local directory = assert(os.getenv("SNOWMOON_TOPOLOGY_DIR"))
local step = assert(({ publish = 1, shrink = 2, expand = 3 })[phase])
assert(device == "cuda" and size == (phase == "shrink" and 1 or 2), "unexpected topology phase and world size")

local distributed = sm.distributed
local id
if rank == 0 then
    id = distributed.unique_id()
    files.atomic_write(rendezvous, function(file) assert(file:write(id)) end, false)
else
    id = files.with_file(rendezvous, "rb", function(file) return assert(file:read("*a")) end)
end
local group = distributed.init({ id = id, rank = rank, size = size })

local function network()
    return sm.nn.Module(function() end)
        :register_parameter("small", sm.ones({ 1 }, { device = device, requires_grad = true }))
        :register_parameter("uneven", sm.tensor({ 1, 2, 3, 4, 5 }, { 5 }, { device = device, requires_grad = true }))
end

local function optimizer(model)
    local parameters = {}
    for name, value in model:named_parameters() do parameters[name] = value end
    return sm.optim.AdamW({ { params = parameters.small and { parameters.small } or {}, lr = 0.01 },
        { params = { parameters.uneven }, lr = 0.05 } }, { weight_decay = 0.1 })
end

local values = { 0.25, -0.125, 0.0625 }
local function update(optim, index)
    for _, parameter in ipairs(optim:parameters()) do
        parameter.grad = sm.full(parameter:shape(), values[index], { device = device })
    end
    optim:step()
end

local sharded, reference = group:shard(network()), network()
local resumed, baseline = optimizer(sharded), optimizer(reference)
if step > 1 then sharded:load_global_checkpoint(directory .. "/step-" .. (step - 1) .. ".chk", resumed) end
for index = 1, step do update(baseline, index) end
update(resumed, step)

local weights = sharded:global_state_dict().tensors
local moments = sharded:global_optimizer_state_dict(resumed)
local baseline_moments = baseline:state_dict().states
assert(moments.parameter_groups.small == 1 and moments.parameter_groups.uneven == 2)
assert(moments.groups[1].count == 1 and moments.groups[2].count == 1)
local function same(actual, expected)
    check.tensor(actual, expected:shape(), expected:to_table({ flat = true }), 1e-7)
end
for index, name in ipairs({ "small", "uneven" }) do
    same(weights["parameter." .. name], reference[name])
    local actual, expected = moments.states[name], baseline_moments[index]
    assert(actual.step == expected.step and actual.step == step)
    same(actual.first, expected.first)
    same(actual.second, expected.second)
end
sharded:publish_global_checkpoint(directory .. "/step-" .. step .. ".chk", resumed)
group:close()
print(("PASS NCCL %s | rank %d/%d | update %d | grouped weights and both AdamW moments"):format(phase, rank, size, step))
