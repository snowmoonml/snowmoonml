-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local poisson_input = sm.tensor({ 0, 1 }, { 2 })
local poisson_target = sm.tensor({ 2, 3 }, { 2 })
local poisson = sm.nn.poisson_nll_loss(poisson_input, poisson_target, { reduction = "none" })
local expected_second = math.exp(1) - 3
check.tensor(poisson, { 2 }, { 1, expected_second }, 1e-5)
assert(math.abs(sm.nn.poisson_nll_loss(poisson_input, poisson_target):get()
    - (1 + expected_second) / 2) < 1e-5)
local full = sm.nn.poisson_nll_loss(poisson_input, poisson_target, { reduction = "none", full = true })
local full_second = expected_second + 3 * math.log(3) - 3
check.tensor(full, { 2 }, { 1 + 2 * math.log(2) - 2, full_second }, 1e-5)
local nonlog = sm.nn.poisson_nll_loss(sm.tensor({ 1, 2 }, { 2 }), sm.tensor({ 1, 1 }, { 2 }),
    { log_input = false, reduction = "none" })
check.tensor(nonlog, { 2 }, { 1 - math.log(1 + 1e-8), 2 - math.log(2 + 1e-8) }, 1e-5)
local poisson_module = sm.nn.PoissonNLLLoss({ reduction = "sum" })
assert(math.abs(poisson_module(poisson_input, poisson_target):get() - (1 + expected_second)) < 1e-5)
local zero_full = sm.nn.poisson_nll_loss(poisson_input, sm.tensor({ 0, 0 }, { 2 }),
    { reduction = "sum", full = true })
assert(math.abs(zero_full:get() - (math.exp(0) + math.exp(1))) < 1e-5)
local poisson_grad = sm.grad(function(value)
    return sm.nn.poisson_nll_loss(value, poisson_target)
end)(poisson_input)
assert(poisson_grad:isfinite():all():get())
check.fails("non-negative", function()
    sm.nn.poisson_nll_loss(poisson_input, sm.tensor({ -1, 1 }, { 2 }))
end)
check.fails("log_input must be a boolean", function()
    sm.nn.poisson_nll_loss(poisson_input, poisson_target, { log_input = 1 })
end)

local gaussian_input = sm.tensor({ 0, 0 }, { 2 })
local gaussian_target = sm.tensor({ 0, 2 }, { 2 })
local variance = sm.tensor({ 1, 4 }, { 2 })
local gaussian = sm.nn.gaussian_nll_loss(gaussian_input, gaussian_target, variance, { reduction = "none" })
check.tensor(gaussian, { 2 }, { 0, 0.5 * (math.log(4) + 1) }, 1e-5)
local gaussian_full = sm.nn.gaussian_nll_loss(gaussian_input, gaussian_target, variance,
    { reduction = "none", full = true })
local constant = 0.5 * math.log(2 * math.pi)
check.tensor(gaussian_full, { 2 }, { constant, 0.5 * (math.log(4) + 1) + constant }, 1e-5)
local gaussian_module = sm.nn.GaussianNLLLoss({ reduction = "sum" })
assert(math.abs(gaussian_module(gaussian_input, gaussian_target, variance):get()
    - 0.5 * (math.log(4) + 1)) < 1e-5)
local clamped = sm.nn.gaussian_nll_loss(gaussian_input, gaussian_target, sm.tensor({ 0, 0 }, { 2 }),
    { reduction = "none", eps = 1e-4 })
assert(math.abs(clamped:get(1) - 0.5 * math.log(1e-4)) < 1e-4
    and math.abs(clamped:get(2) - 0.5 * (math.log(1e-4) + 4 / 1e-4)) < 0.01)
local gaussian_grad = sm.grad(function(value, var)
    return sm.nn.gaussian_nll_loss(value, gaussian_target, var)
end)(gaussian_input, variance)
assert(gaussian_grad:isfinite():all():get())
local bf = sm.nn.gaussian_nll_loss(gaussian_input:cast("bfloat16"), gaussian_target:cast("bfloat16"),
    variance:cast("bfloat16"))
assert(bf:isfinite():all():get())
check.fails("matching shapes", function()
    sm.nn.gaussian_nll_loss(gaussian_input, gaussian_target, sm.ones({ 3 }))
end)
check.fails("eps must be a positive", function()
    sm.nn.gaussian_nll_loss(gaussian_input, gaussian_target, variance, { eps = 0 })
end)
print("PASS poisson_nll_loss, PoissonNLLLoss, gaussian_nll_loss, and GaussianNLLLoss")
