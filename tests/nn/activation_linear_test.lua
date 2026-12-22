-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local tape = require("snowmoon.autograd.tape")
local device = arg[1] or "cpu"

local function tensor(values, shape)
    return sm.tensor(values, shape, { device = device })
end

local function close(a, b)
    if a:numel() > 0 then assert((a - b):abs():max():get() < 3e-6) end
end

local x = tensor({ 0, 0.75, -2, 2, -0.5, 3 }, { 3, 2 }):transpose(1, 2)
local w = tensor({ 1, 3, -0.5, 0.25, -2, 0.6 }, { 2, 3 })
local b = tensor({ -1, 0.5 })
local seed = tensor({ 1, 2, -0.75, 0.5 }, { 2, 2 })
local relu = sm.nn.ReLU()
for name, activate in pairs({ relu = relu, silu = sm.nn.silu }) do
    local project = sm.nn[name .. "_linear"]
    local function reference(input, weight, bias)
        local output = activate(input):matmul(weight:transpose(1, 2))
        return bias and output + bias or output
    end

    local report = {}
    for _, positions in ipairs({ { 1 }, { 2 }, { 1, 2, 3 } }) do
        local function objective(fn, ...)
            return (fn(...) * seed):sum()
        end
        local selected = { argnums = positions }
        local value, grads = sm.remat_scope({ mode = name, report = report },
            sm.value_and_grad(function(...) return objective(project, ...) end, selected), x, w, b)
        local expected, expected_grads =
            sm.value_and_grad(function(...) return objective(reference, ...) end, selected)(x, w, b)
        close(value, expected)
        for i = 1, #positions do close(grads[i], expected_grads[i]) end
    end
    assert(report[name] == 3)

    local input = x:clone():requires_grad_()
    local weight = w:clone():requires_grad_()
    local basic = project(input, weight)
    assert(tape.node(tape.graph(), basic).definition.name == name .. "_linear")
    basic:backward(seed)
    if name == "relu" then assert(input.grad:get(1, 1) == 0) end

    local automatic = {}
    sm.remat_scope({ mode = "auto", min_bytes = 25, report = automatic }, project, input, weight)
    assert(automatic[name] == nil)
    sm.remat_scope({ mode = "auto", min_bytes = 24, report = automatic }, project, input, weight)
    assert(automatic[name] == 1)

    local untracked = project(x, w, b)
    assert(not untracked:requires_grad())
    close(sm.jit(project)(x, w, b), untracked)
    local function curvature(fn)
        return sm.grad(sm.grad(function(scale)
            return (fn(x * scale, w, b) * seed):sum()
        end))(tensor({ 1.25 }, {}))
    end
    close(curvature(project), curvature(reference))

    local empty = tensor({}, { 0, 3 })
    check.tensor(project(empty, w, b), { 0, 2 }, {})
    local stale = project(input, weight)
    sm.no_grad(function() input:add_(1) end)
    check.fails(name .. "_linear saved input 1 was modified in place", function() stale:backward(seed) end)
end

print("PASS " .. device .. " ReLU and SiLU projection recomputation, policy, and gradient parity")
