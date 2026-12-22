-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local tape = require("snowmoon.autograd.tape")
local device = arg[1] or "cpu"

local function tensor(values, shape)
    return sm.tensor(values, shape, { device = device })
end

local function equal(a, b, tolerance)
    assert((a - b):abs():max():get() <= (tolerance or 0))
end

local function layer(options)
    options = options or {}
    options.device, options.epsilon = device, 0.25
    local norm = sm.nn.BatchNorm(2, options):train()
    if norm.weight then
        sm.no_grad(function()
            norm.weight:copy_(tensor({ 0.7, -1.25 }))
            norm.bias:copy_(tensor({ 0.15, -0.2 }))
        end)
    end
    return norm
end

local data = tensor({ 1, 3, -2, 0.25, 7, 2, -3, 6 }, { 2, 4 }):transpose(1, 2)
local seed = tensor({ 1, 2, 5, 3, -2, 0.5, 1.5, -1 }, { 2, 4 }):transpose(1, 2)
for _, format in ipairs({ "float32", "bfloat16" }) do
    for _, compiled in ipairs({ false, true }) do
        local a, b = layer(), layer()
        local input = format == "float32" and data or data:cast(format)
        local x, y = input:detach():requires_grad_(), input:detach():requires_grad_()
        local run = compiled and sm.jit(b) or function(value) return b(value) end
        local report = {}
        local before = sm.remat_scope("off", run, input)
        assert(tape.node(tape.graph(), before).definition.name ~= "batch_norm_recompute")
        a(input)
        local expected = a(x)
        local result = sm.remat_scope({ mode = "batch_norm", report = report }, run, y)
        local node = tape.node(tape.graph(), result)
        assert(node.definition.name == "batch_norm_recompute" and report.batch_norm == 1)
        assert(node.plan.mean:numel() == 2 and node.plan.divisor:numel() == 2)
        assert(result:dtype() == format)
        equal(result:cast("float32"), expected:cast("float32"))
        equal(a.running_mean, b.running_mean)
        equal(a.running_var, b.running_var)

        -- A later forward and a mode switch must not affect a pending backward.
        local next_batch = (data * 2):cast(format)
        a(next_batch)
        run(next_batch)
        b:eval()
        local mean, variance = b.running_mean:clone(), b.running_var:clone()
        for _ = 1, 2 do
            y:zero_grad()
            b.weight:zero_grad()
            b.bias:zero_grad()
            x:zero_grad()
            a.weight:zero_grad()
            a.bias:zero_grad()
            result:backward(seed, { retain_graph = true })
            expected:backward(seed, { retain_graph = true })
            equal(y.grad, x.grad, 3e-6)
            equal(b.weight.grad, a.weight.grad, 3e-6)
            equal(b.bias.grad, a.bias.grad, 3e-6)
            assert(b.running_mean:version() == 3 and b.running_var:version() == 3)
            equal(b.running_mean, mean)
            equal(b.running_var, variance)
        end
        sm.no_grad(run, input)
        assert(b.running_mean:version() == 3)
    end
end

local unchanging = layer({ momentum = 0, affine = false })
local report = {}
local input = data:detach():requires_grad_()
local function fixed(x) return unchanging(x) end
sm.remat_scope({ mode = "auto", min_bytes = 33, report = report }, fixed, input)
assert(report.batch_norm == nil)
local result = sm.remat_scope({ mode = "auto", min_bytes = 32, report = report }, fixed, input)
result:backward(seed)
assert(report.batch_norm == 1 and unchanging.running_mean:version() == 0 and unchanging.running_var:version() == 0)

local weight_only = layer()
local run = sm.jit(weight_only)
local result_by_weight = sm.remat_scope("batch_norm", run, data)
local stale = data:detach()
sm.no_grad(function() stale:add_(1) end)
check.fails("batch_norm_recompute saved input 1 was modified in place", function()
    result_by_weight:backward(seed)
end)
assert(weight_only.running_mean:version() == 1 and weight_only.running_var:version() == 1)

local tracked = data:clone():requires_grad_()
local by_input = sm.remat_scope("batch_norm", run, tracked)
sm.no_grad(function() weight_only.weight:add_(1) end)
check.fails("batch_norm_recompute saved input 2 was modified in place", function() by_input:backward(seed) end)
assert(weight_only.running_mean:version() == 2 and weight_only.running_var:version() == 2)

print("PASS " .. device .. " BatchNorm remat parity, replay policy, retained backward, and single statistics updates")
