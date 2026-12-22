-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local schedules = sm.optim.schedules

local rate = schedules.warmup_cosine{ initial_lr = 0.02, peak_lr = 0.1, min_lr = 0.01, warmup_steps = 2, total_steps = 6 }
assert(rate(0) == 0.02 and rate(2) == 0.1 and rate(6) == 0.01 and rate(100) == 0.01)
assert(math.abs(rate(1) - 0.06) < 1e-12 and math.abs(rate(4) - 0.055) < 1e-12)
assert(schedules.warmup_cosine{ peak_lr = 0.1, warmup_steps = 0, total_steps = 6 }(0) == 0.1)
local step = schedules.step_decay{ initial_lr = 0.125, step_size = 2, gamma = 0.5 }
assert(step(0) == 0.125 and step(1) == 0.125 and step(2) == 0.0625 and step(4) == 0.03125)
check.fails("completed_updates", function() rate(-1) end)
check.fails("total_steps", function() schedules.warmup_cosine{ peak_lr = 1, warmup_steps = 6, total_steps = 6 } end)

local decay = schedules.cosine_decay{ initial_lr = 1e-3, min_lr = 1e-4, decay_steps = 4900 }
for update = 0, 4900 do
    local previous = 1e-4 + 9e-4 * 0.5 * (1 + math.cos(math.pi * update / 4900))
    assert(decay(update) == previous, "Shakespeare decay changed at " .. update)
end
local parameter = sm.tensor({ 1 })
parameter.grad = sm.tensor({ 1 })
sm.optim.SGD({ parameter }):step(step(2))
check.tensor(parameter, { 1 }, { 0.9375 })
print("PASS learning-rate schedule boundaries and unchanged Shakespeare cosine rates")
