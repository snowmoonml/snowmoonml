-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local input = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 })
local running_mean = sm.tensor({ 0, 0 }, { 2 })
local running_var = sm.tensor({ 1, 1 }, { 2 })
local weight = sm.tensor({ 1.5, 0.5 }, { 2 })
local bias = sm.tensor({ 0.25, -0.25 }, { 2 })
local eval = sm.nn.batch_norm(input, {
    weight = weight, bias = bias, running_mean = running_mean, running_var = running_var,
    training = false, epsilon = 1e-5,
})
local expected = sm.nn.BatchNorm(2, { weight = weight, bias = bias, epsilon = 1e-5 }):eval()
expected.running_mean:copy_(running_mean)
expected.running_var:copy_(running_var)
check.tensor(eval, { 2, 2 }, expected(input):to_table({ flat = true }), 1e-6)
assert(sm.nn.batch_norm == sm.nn.functional.batch_norm)
assert(sm.batch_norm == sm.nn.batch_norm)
check.tensor(input:batch_norm({ weight = weight, bias = bias, running_mean = running_mean,
    running_var = running_var, training = false, epsilon = 1e-5 }), { 2, 2 }, eval:to_table({ flat = true }), 1e-6)

local train_mean = sm.tensor({ 0, 0 }, { 2 })
local train_var = sm.tensor({ 1, 1 }, { 2 })
local train = sm.nn.batch_norm(input, {
    running_mean = train_mean, running_var = train_var, training = true, momentum = 0.5, epsilon = 1e-5,
})
local module = sm.nn.BatchNorm(2, { epsilon = 1e-5, momentum = 0.5 }):train()
local module_out = module(input)
assert(train:shape()[1] == 2 and train:shape()[2] == 2)
check.tensor(train, { 2, 2 }, module_out:to_table({ flat = true }), 1e-5)
check.tensor(train_mean, { 2 }, { 1, 1.5 }, 1e-6)
-- corrected variance per channel is 2, momentum 0.5 from initial variance 1 -> 1.5
check.tensor(train_mean, { 2 }, module.running_mean:to_table({ flat = true }), 1e-6)
check.tensor(train_var, { 2 }, module.running_var:to_table({ flat = true }), 1e-6)
local bf = sm.nn.batch_norm(sm.cast(input, "bfloat16"), {
    running_mean = running_mean, running_var = running_var, training = false,
})
assert(bf:dtype() == "bfloat16")
check.fails("evaluation requires running_mean and running_var", function()
    sm.nn.batch_norm(input)
end)
check.fails("must be provided together", function()
    sm.nn.batch_norm(input, { running_mean = running_mean })
end)
check.fails("unknown batch_norm option", function()
    sm.nn.batch_norm(input, { bogus = true })
end)
print("PASS functional batch_norm eval/training parity, running-stat updates, BF16, validation")
