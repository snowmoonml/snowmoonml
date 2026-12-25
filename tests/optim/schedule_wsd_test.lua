-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local linear = sm.optim.schedules.warmup_stable_decay({
    initial_lr = 0, peak_lr = 1, min_lr = 0.1, warmup_steps = 2, stable_steps = 2, decay_steps = 4,
})
assert(math.abs(linear(0) - 0) < 1e-9 and math.abs(linear(1) - 0.5) < 1e-9)
assert(math.abs(linear(2) - 1) < 1e-9 and math.abs(linear(3) - 1) < 1e-9)
assert(math.abs(linear(4) - 1) < 1e-9)
assert(math.abs(linear(6) - 0.55) < 1e-9)
assert(math.abs(linear(8) - 0.1) < 1e-9 and math.abs(linear(99) - 0.1) < 1e-9)
local cosine = sm.optim.schedules.warmup_stable_decay({
    peak_lr = 1, min_lr = 0, warmup_steps = 1, stable_steps = 1, decay_steps = 4, decay = "cosine",
})
assert(math.abs(cosine(0) - 0) < 1e-9 and math.abs(cosine(1) - 1) < 1e-9)
assert(math.abs(cosine(2) - 1) < 1e-9)
assert(math.abs(cosine(4) - 0.5) < 1e-9 and math.abs(cosine(6) - 0) < 1e-9)
local sqrt = sm.optim.schedules.warmup_stable_decay({
    initial_lr = 0.5, peak_lr = 2, min_lr = 0, warmup_steps = 2, stable_steps = 0, decay_steps = 4, decay = "sqrt",
})
assert(math.abs(sqrt(0) - 0.5) < 1e-9 and math.abs(sqrt(1) - 1.25) < 1e-9)
assert(math.abs(sqrt(2) - 2) < 1e-9 and math.abs(sqrt(4) - 2 * (1 - math.sqrt(0.5))) < 1e-9
    and math.abs(sqrt(6) - 0) < 1e-9)
check.fails("decay must be", function()
    sm.optim.schedules.warmup_stable_decay({ peak_lr = 1, warmup_steps = 1, stable_steps = 1,
        decay_steps = 1, decay = "bogus" })
end)
check.fails("warmup_steps must be an exact integer", function()
    sm.optim.schedules.warmup_stable_decay({ peak_lr = 1, warmup_steps = 1.5, stable_steps = 1, decay_steps = 1 })
end)
print("PASS warmup_stable_decay linear/cosine/sqrt schedules and validation")
