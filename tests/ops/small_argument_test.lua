-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = sm.tensor({ 0 }):device()
local function tensor(values, shape)
    return sm.tensor(values, shape, { device = device })
end

local tiny = 2^-30
local negative_zero = -1 / math.huge
local input = tensor({ tiny, 7, -tiny, 7 }, { 2, 2 }):slice(2, 1, 1)
for _, name in ipairs({ "log1p", "expm1" }) do
    local fn = sm[name]
    check.tensor(fn(input), { 2, 1 }, { tiny, -tiny })
    assert(1 / fn(tensor({ negative_zero }, {})):get() == -math.huge)
    local mutable = input:clone()
    mutable[name .. "_"](mutable)
    assert(mutable:version() == 1 and input:version() == 0)
    check.tensor(mutable, { 2, 1 }, { tiny, -tiny })
    check.gradient(fn, { tensor({ -0.5, 0.125, 1.5 }) })
end

local edge = tensor({ -1 + 2^-24, -1, -1.01, math.huge })
local logs = sm.log1p(edge)
assert(math.abs(logs:get(1) + 24 * math.log(2)) < 1e-6)
assert(logs:get(2) == -math.huge and logs:get(3) ~= logs:get(3) and logs:get(4) == math.huge)
local exps = sm.expm1(tensor({ -math.huge, math.huge, 0 / 0 }))
assert(exps:get(1) == -1 and exps:get(2) == math.huge and exps:get(3) ~= exps:get(3))

local saturated = tensor({ -40 }):requires_grad_()
local tail = saturated:expm1():sum()
assert(tail:get() == -1)
tail:backward()
check.tensor(saturated.grad, { 1 }, { math.exp(-40) }, 2e-25)
local near_endpoint = tensor({ -1 + 2^-24 }):requires_grad_()
near_endpoint:log1p():sum():backward()
check.tensor(near_endpoint.grad, { 1 }, { 2^24 })

local compiled = sm.jit(function(x) return x:log1p():expm1() end)
for _, values in ipairs({ { tiny, -tiny }, { -tiny, 2 * tiny } }) do
    check.tensor(compiled(tensor(values)), { 2 }, values)
end

print("PASS " .. device .. " log1p and expm1 tails, domain endpoints, gradients, mutation, and JIT")
