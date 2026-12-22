-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local log = math.log

local device = arg[1] or "cpu"
local function tensor(values, shape)
    return sm.tensor(values, shape, { device = device })
end

local log_scores = { log(0.5), -math.huge, log(0.5), log(0.25), log(0.25), log(0.5) }
local targets = tensor({ 1, 0, 0, 0.25, 0.5, 0.25 }, { 2, 3 }):requires_grad_()
local log_targets = tensor({ 0, -math.huge, -math.huge, log(0.25), log(0.5), log(0.25) }, { 2, 3 }):requires_grad_()
local scores = tensor(log_scores, { 2, 3 }):requires_grad_()
local kl_div = sm.nn.kl_div
check.tensor(kl_div(scores, targets, { reduction = "none" }), { 2 }, { log(2), 0.25 * log(2) }, 1e-7)
check.tensor(kl_div(scores, targets), {}, { 0.625 * log(2) }, 1e-7)
check.tensor(kl_div(scores:transpose(1, 2), targets:transpose(1, 2), { axis = 1, reduction = "sum" }),
    {}, { 1.25 * log(2) }, 1e-7)
local compiled = sm.jit(function(a, b)
    return kl_div(a, b, { log_target = true, reduction = "parts" })
end)
local total, count = compiled(scores, log_targets)
check.tensor(total, {}, { 1.25 * log(2) }, 1e-7)
check.tensor(count, {}, { 2 })
assert(count:device() == device and count:dtype() == "float32")
total:backward()
local score_gradient = { -1, 0, 0, -0.25, -0.5, -0.25 }
check.tensor(scores.grad, { 2, 3 }, score_gradient, 1e-7)
check.tensor(log_targets.grad, { 2, 3 }, { 1 + log(2), 0, 0, 0.25, 0.5 * (1 + log(2)), 0.25 * (1 - log(2)) }, 1e-7)
scores:zero_grad()
kl_div(scores, targets, { reduction = "sum" }):backward()
check.tensor(scores.grad, { 2, 3 }, score_gradient, 1e-7)
check.tensor(targets.grad, { 2, 3 }, { 1 + log(2), 0, 0, 1, 1 + log(2), 1 - log(2) }, 1e-7)

local student = tensor({ 1.2, -0.3, -0.8 }):requires_grad_()
local teacher = tensor({ 0.1, 0.7, 0.2 })
local optimizer = sm.optim.SGD({ student }, { lr = 0.75 })
local function distill()
    return kl_div(sm.nn.log_softmax(student), teacher)
end
local initial = distill():get()
for _ = 1, 50 do
    optimizer:zero_grad()
    distill():backward()
    optimizer:step()
end
assert(initial > 0.5 and math.abs(distill():get()) < 2e-5)
check.tensor(sm.nn.softmax(student), { 3 }, { 0.1, 0.7, 0.2 }, 0.002)

local sequence = scores:reshape({ 1, 2, 3 })
local sequence_target = targets:reshape({ 1, 2, 3 })
check.tensor(kl_div(sequence, sequence_target), {}, { 0.625 * log(2) }, 1e-7)
check.tensor(kl_div(tensor({ -1000, 0 }), tensor({ 1, 0 })), {}, { 1000 })
check.tensor(kl_div(tensor({ -math.huge, 0 }), tensor({ 1, 0 })), {}, { math.huge })
local empty = sm.zeros({ 0, 3 }, { device = device })
local empty_sum, empty_count = kl_div(empty, empty, { reduction = "parts" })
check.tensor(empty_sum, {}, { 0 })
check.tensor(empty_count, {}, { 0 })
check.fails("matching shapes", function() kl_div(scores, tensor({ 1, 0, 0 })) end)
check.fails("non-empty class axis", function() kl_div(empty, empty, { axis = 1 }) end)
check.fails("log_target must be a boolean", function() kl_div(scores, targets, { log_target = 0 }) end)

print("PASS " .. device .. " KL divergence, zero mass, log targets, axes, JIT, gradients, and distillation")
