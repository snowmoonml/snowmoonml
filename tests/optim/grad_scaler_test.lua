-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }
local function scalar(value)
    return sm.tensor({ value }, { 1 }, options):requires_grad_()
end

local p, q = scalar(1), scalar(1)
local half_one = sm.ones({ 1 }, { dtype = "float16", device = device })
local function product()
    return p:cast("float16"):matmul(half_one)
end

local scaler = sm.optim.GradScaler({ growth_interval = 2 })
local optimizer = sm.optim.AdamW({ p, q }, { lr = 0.01, weight_decay = 0 })

-- A cotangent smaller than binary16's least subnormal disappears without scaling.
local unscaled_loss = product() * 2^-26
unscaled_loss:backward()
assert(p.grad:get(1) == 0)
optimizer:zero_grad()
scaler:scale(product() * 2^-26 + q:sum() / 4):backward()
local scaled = p.grad
local gradients = scaler:unscale({ scaled, q.grad })
assert(gradients[1]:get(1) == 2^-26 and gradients[2]:get(1) == 0.25)
assert(p.grad == scaled and p.grad:get(1) == 2^-10)
assert(scaler:step(optimizer))

optimizer:zero_grad()
local before = optimizer:state_dict()
local old_p, old_q = p:get(1), q:get(1)
local version_p, version_q = p:version(), q:version()
scaler:scale(product() + q:sum() / 4):backward()
assert(p.grad:get(1) == math.huge and q.grad:get(1) == 16384)
assert(scaler:step(optimizer) == false)
assert(scaler:get_scale() == 32768)
assert(p:version() == version_p and q:version() == version_q and p:get(1) == old_p and q:get(1) == old_q)
local after = optimizer:state_dict()
for i = 1, 2 do
    assert(before.states[i].step == after.states[i].step)
    assert(before.states[i].first:get(1) == after.states[i].first:get(1))
    assert(before.states[i].second:get(1) == after.states[i].second:get(1))
end

optimizer:zero_grad()
-- Both microbatches use the same scale, and it advances once after the update.
for _ = 1, 2 do scaler:scale(product() / 2 + q:sum() / 8):backward() end
assert(scaler:get_scale() == 32768)
assert(scaler:step(optimizer))
assert(scaler:state_dict().growth_tracker == 1)

local path = os.tmpname()
os.remove(path)
sm.checkpoint.save(path, { scaler = scaler })
local restored = sm.optim.GradScaler({ growth_interval = 2 })
sm.checkpoint.load(path, { scaler = restored })
os.remove(path)
assert(restored:get_scale() == 32768 and restored:state_dict().growth_tracker == 1)

optimizer:zero_grad()
restored:scale(product() + q:sum() / 4):backward()
assert(restored:step(optimizer, { max_grad_norm = 0.5 }))
assert(restored:get_scale() == 65536 and optimizer:state_dict().states[1].step == 3)
assert(restored:unscale({ sm.full({ 2 }, 0 / 0, options) }) == nil)
local view = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, options):transpose(1, 2)
local unscaled = restored:unscale({ false, view })
assert(unscaled[1] == false)
check.tensor(unscaled[2], { 2, 2 }, { 1 / 65536, 3 / 65536, 2 / 65536, 4 / 65536 }, 0)
check.fails("GradScaler requires at least one gradient", function() restored:unscale({ false }) end)

print("PASS " .. device .. " loss scaling underflow, overflow skip, accumulation, clipping, growth, and checkpoint restore")
