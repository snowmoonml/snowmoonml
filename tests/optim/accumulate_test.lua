-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local function tensor(values, shape)
    return sm.tensor(values, shape, { device = device })
end

local function indices(values)
    return sm.indices(values, nil, { device = device })
end

local function iterator(items)
    local next_index = 0
    return function()
        next_index = next_index + 1
        return items[next_index]
    end
end

local function close(actual, expected)
    check.tensor(actual:to("cpu"), expected:shape(), expected:to_table({ flat = true }), 2e-6)
end

local x = tensor({ 1, 0, 2, 3, 0, 1, -1, 4, 0, 0, 2, 1 }, { 6, 2 })
local ids = indices({ 1, -100, 2, 2, -100, 1 })
local weights = tensor({ 0.25, 2 })
local samples = tensor({ 1, 0.5, 0, 2, 3, 0.5 })
local active = sm.tensor({ true, true, true, true, false, true }, nil, { device = device, dtype = "bool" })
local compiled_parts = sm.jit(function(logits, targets)
    return sm.nn.cross_entropy(logits, targets, { reduction = "parts" })
end)
local compiled_sum, compiled_count = compiled_parts(x, indices({ 1, 2, 1, 1, 2, 2 }))
assert(compiled_count:get() == 6 and compiled_sum:get() > 0)

for _, mode in ipairs({ "weight_sum", "active_count" }) do
    local full = tensor({ 0.2, -0.1, 0.25, -0.5 }, { 2, 2 }):requires_grad_()
    local split = full:clone():detach():requires_grad_()
    local unused = tensor({ 5 }):requires_grad_()
    local full_optimizer = sm.optim.AdamW({ full }, { lr = 0.01, weight_decay = 0.2 })
    local split_optimizer = sm.optim.AdamW({ split, unused }, { lr = 0.01, weight_decay = 0.2 })

    local function loss(parameter, first, last, reduction)
        return sm.nn.cross_entropy(x:slice(1, first, last):matmul(parameter), ids:slice(1, first, last), {
            class_weight = weights, sample_weight = samples:slice(1, first, last), ignore_index = -100,
            mask = active:slice(1, first, last), normalization = mode, label_smoothing = 0.25, reduction = reduction,
        })
    end

    for _ = 1, 2 do
        full_optimizer:zero_grad()
        local whole = loss(full, 1, 6, "mean")
        whole:backward()
        local expected_loss = whole:get()
        local saved_grad = split.grad
        local mean, grads, mass = sm.optim.accumulate_gradients(split_optimizer:parameters(),
            iterator({ { 1, 1 }, { 2, 3 }, { 4, 6 } }), function(bounds)
                return loss(split, bounds[1], bounds[2], "parts")
            end)
        assert(split.grad == saved_grad and unused.grad == nil)
        assert(grads[2] == false)
        assert(math.abs(mean - expected_loss) < 2e-6)
        assert(mass == (mode == "weight_sum" and 4.265625 or 4))
        close(grads[1], full.grad)
        local full_norm = sm.optim.clip_grad_norm_({ full }, 0.05)
        local clipped, split_norm = sm.optim.clip_by_global_norm(grads, 0.05)
        assert(math.abs(full_norm - split_norm) < 2e-6)
        full_optimizer:step()
        split_optimizer:step_with_grads(clipped)
        close(split, full)
        local a, b = full_optimizer:state_dict().states[1], split_optimizer:state_dict().states[1]
        assert(a.step == b.step)
        close(b.first, a.first)
        close(b.second, a.second)
        assert(split_optimizer:state_dict().states[2] == false and unused:get(1) == 5)
    end
end

local p = tensor({ 2 }, {}):requires_grad_()
local no_loss, no_grads, no_weight = sm.optim.accumulate_gradients({ p }, iterator({ 1, 2 }), function()
    return p * 0, tensor({ 0 }, {})
end)
assert(no_loss == 0 and no_grads == nil and no_weight == 0)
local empty_mean, empty_grads = sm.optim.accumulate_gradients({ p }, iterator({}), function() error("empty") end)
assert(empty_mean == 0 and empty_grads == nil)
local numeric_mean, numeric_grads, numeric_weight = sm.optim.accumulate_gradients({ p }, iterator({ 1, 4 }), function(n)
    return p * n, n
end)
assert(numeric_mean == 2 and numeric_weight == 5 and numeric_grads[1]:get() == 1)

check.fails("independent of gradients", function()
    sm.optim.accumulate_gradients({ p }, iterator({ 1 }), function() return p, p end)
end)
check.fails("finite and non-negative", function()
    sm.optim.accumulate_gradients({ p }, iterator({ 1, 2 }), function(n)
        return p, tensor({ n == 1 and -1 or 2 }, {})
    end)
end)
check.fails("zero loss sum", function()
    sm.optim.accumulate_gradients({ p }, iterator({ 1 }), function() return p, 0 end)
end)
local old_grad = tensor({ 11 }, {})
p.grad = old_grad
check.fails("failed input", function()
    sm.optim.accumulate_gradients({ p }, iterator({ 1, 2 }), function(n)
        if n == 2 then error("failed input") end
        return p * 2, 1
    end)
end)
assert(p.grad == old_grad and p:get() == 2)

do
    local bf_parameter = sm.tensor({ 1, 2 }, { 2 }, { device = device, dtype = "bfloat16" }):requires_grad_()
    local mean, grads = sm.optim.accumulate_gradients({ bf_parameter }, iterator({ 1, 2 }), function(n)
        local wide = bf_parameter:cast("float32")
        return (wide * n):sum(), 1
    end)
    assert(math.abs(mean - 4.5) <= 1e-6 and grads[1]:dtype() == "float32")
    assert(math.abs(grads[1]:get(1) - 1.5) <= 1e-6 and math.abs(grads[1]:get(2) - 1.5) <= 1e-6)
end
print("PASS " .. device .. " uneven, masked, weighted gradient accumulation and AdamW equivalence")
