-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg and arg[1]
if device ~= nil then
    assert(device == "cpu" or device == "cuda", "expected cpu or cuda device")
    if device == "cuda" then
        local original = sm.tensor
        local function default_cuda(create)
            return function(values, shape, options)
                local settings = { device = "cuda" }
                for key, value in pairs(options or {}) do settings[key] = value end
                return create(values, shape, settings)
            end
        end
        sm.tensor, sm.indices = default_cuda(original), default_cuda(sm.indices)
    end
end

local targets = sm.indices({ 2, 1, 1, 2 }, { 2, 2 }):select(2, 2)
local logits = sm.tensor({ 0, 0, 0, 0 }, { 2, 2 }):requires_grad_()
local loss = sm.nn.cross_entropy(logits, targets)
check.tensor(loss, {}, { math.log(2) }, 1e-6)
loss:backward()
check.tensor(logits.grad, { 2, 2 }, { -0.25, 0.25, 0.25, -0.25 }, 1e-6)

local large = sm.tensor({ 10000, 9999 }, { 1, 2 })
check.tensor(sm.nn.cross_entropy(large, sm.indices({ 1 })), {}, { math.log(1 + math.exp(-1)) }, 1e-6)
check.gradient(function(x) return sm.nn.cross_entropy(x, targets) end,
    { sm.tensor({ 1, 0.2, -0.5, 1.5 }, { 2, 2 }) })
check.fails("use sm.indices", function() sm.nn.cross_entropy(large, sm.tensor({ 1 })) end)
check.fails("class out of range", function() sm.nn.cross_entropy(large, sm.indices({ 0 })) end)
check.fails("one target per sample", function() sm.nn.cross_entropy(large, targets) end)

do
    local shape = { 1, 2, 2, 3 }
    local values = { 0, 0, 0, 0, 0, 0, math.huge, 0 / 0, -math.huge, 0, 0, 0 }
    local raw = sm.tensor(values, shape):requires_grad_()
    local spatial = sm.indices({ 1, 3, -8, 0 }, { 1, 2, 2 })
    local mask = sm.tensor({ true, true, false, true }, { 1, 2, 2 }, { device = raw:device(), dtype = "bool" })
    local loss = sm.nn.cross_entropy(raw, spatial, { mask = mask, ignore_index = 0, reduction = "none" })
    check.tensor(loss, { 1, 2, 2 }, { math.log(3), math.log(3), 0, 0 }, 1e-6)
    loss:sum():backward()
    check.tensor(raw.grad, shape, { -2/3, 1/3, 1/3, 1/3, 1/3, -2/3, 0, 0, 0, 0, 0, 0 }, 1e-6)
    local half = raw:detach():cast("bfloat16"):permute({ 1, 4, 2, 3 }):requires_grad_()
    local channel_first = sm.nn.cross_entropy(half, spatial, { axis = 2, mask = mask, ignore_index = 0, reduction = "none" })
    assert(channel_first:dtype() == "float32")
    check.tensor(channel_first, { 1, 2, 2 }, { math.log(3), math.log(3), 0, 0 }, 1e-6)
    channel_first:sum():backward()
    check.tensor(half.grad:permute({ 1, 3, 4, 2 }), shape, sm.to_table(raw.grad, { flat = true }), 1e-6)
    local compiled = sm.jit(function(scores, ids, include)
        return sm.nn.cross_entropy(scores, ids, { axis = 2, mask = include, ignore_index = 0, reduction = "none" })
    end)
    check.tensor(compiled(half:detach(), spatial, mask), { 1, 2, 2 }, { math.log(3), math.log(3), 0, 0 }, 1e-6)
    local vector = sm.tensor({ 1, 1 })
    check.tensor(sm.nn.cross_entropy(vector, sm.indices({ 1 }, {}), { reduction = "none" }), {}, { math.log(2) }, 1e-6)
    check.fails("cross_entropy class axis", function() sm.nn.cross_entropy(raw, spatial, { axis = 0 }) end)
end

do
    local sparse = sm.indices({ 2, 0, 1 })
    local scores = sm.tensor({ 0, 0, 0/0, math.huge, 0, math.log(3) }, { 3, 2 }):requires_grad_()
    local none = sm.nn.cross_entropy(scores, sparse, { ignore_index = 0, reduction = "none" })
    check.tensor(none, { 3 }, { math.log(2), 0, math.log(4) }, 1e-6)
    none:backward(sm.tensor({ 2, 9, 4 }))
    check.tensor(scores.grad, { 3, 2 }, { 1, -1, 0, 0, -3, 3 }, 1e-6)
    scores:zero_grad()
    local mask = sm.tensor({ 1, 1, 0 })
    local mean = sm.nn.cross_entropy(scores, sparse, { ignore_index = 0, mask = mask })
    check.tensor(mean, {}, { math.log(2) }, 1e-6)
    mean:backward()
    check.tensor(scores.grad, { 3, 2 }, { 0.5, -0.5, 0, 0, 0, 0 })

    local finite = sm.tensor({ 0, 0, 4, 3, 0, math.log(3) }, { 3, 2 })
    local labels = sm.indices({ -2, 9223372036854775807LL, 1LL }, nil, { dtype = "int64" })
    local strided_mask = sm.tensor({ 99, 1, 99, 0, 99, -1 }, { 3, 2 }):select(2, 2)
    check.tensor(sm.nn.cross_entropy(finite, labels, { ignore_index = -2, mask = strided_mask, reduction = "sum" }),
        {}, { math.log(4) }, 1e-6)
    check.fails("class out of range", function() sm.nn.cross_entropy(finite, labels, { mask = strided_mask }) end)
    local ignore = 9007199254740993LL
    local wide = sm.indices({ ignore, 9007199254740992LL, 1LL }, nil, { dtype = "int64" })
    check.tensor(sm.nn.cross_entropy(finite, wide, { ignore_index = ignore, mask = strided_mask }),
        {}, { math.log(4) }, 1e-6)
    check.fails("class out of range", function() sm.nn.cross_entropy(finite, wide, { ignore_index = ignore }) end)

    local empty_mask = sm.tensor({ 0, 0, 0 }):requires_grad_()
    for _, reduction in ipairs({ "none", "sum", "mean" }) do
        scores:zero_grad()
        local empty = sm.nn.cross_entropy(scores, labels, { mask = empty_mask, reduction = reduction })
        if reduction == "none" then
            check.tensor(empty, { 3 }, { 0, 0, 0 })
            empty = empty:sum()
        else
            check.tensor(empty, {}, { 0 })
        end
        empty:backward()
        check.tensor(scores.grad, { 3, 2 }, { 0, 0, 0, 0, 0, 0 })
        assert(empty_mask.grad == nil)
    end
    local unmasked = sm.indices({ 2, 2, 1 })
    local baseline = sm.nn.cross_entropy(finite, unmasked):get()
    check.tensor(sm.nn.cross_entropy(finite, unmasked, { reduction = "sum" }), {}, { baseline * 3 }, 1e-6)
    check.gradient(function(x)
        return sm.nn.cross_entropy(x, sparse, { ignore_index = 0, reduction = "none" })
    end, { finite })

    local masked = sm.jit(function(x, indices, active)
        return sm.nn.cross_entropy(x, indices, { ignore_index = 0, mask = active })
    end)
    check.tensor(masked(finite, sparse, mask), {}, { math.log(2) }, 1e-6)
    check.tensor(masked(finite, sparse, strided_mask), {}, { (math.log(2) + math.log(4)) / 2 }, 1e-6)
    check.tensor(masked(finite, sparse, empty_mask), {}, { 0 })
    check.fails("class out of range", function() masked(finite, labels, strided_mask) end)
    local mask_only = sm.jit(function(x, indices, active)
        return sm.nn.cross_entropy(x, indices, { mask = active, reduction = "none" })
    end)
    check.tensor(mask_only(finite, unmasked, sm.tensor({ 1, 0, 1 })), { 3 }, { math.log(2), 0, math.log(4) }, 1e-6)
    check.tensor(mask_only(finite, unmasked, sm.tensor({ 0, 0, 0 })), { 3 }, { 0, 0, 0 })

    check.fails("cross_entropy reduction", function() sm.nn.cross_entropy(finite, sparse, { reduction = "max" }) end)
    check.fails("unknown cross_entropy option", function() sm.nn.cross_entropy(finite, sparse, { ignored = 0 }) end)
    check.fails("cross_entropy mask", function() sm.nn.cross_entropy(finite, sparse, { mask = sm.tensor({ 1, 0 }) }) end)
    check.fails("cross_entropy mask", function() sm.nn.cross_entropy(finite, sparse, { mask = sparse }) end)
    check.fails("cross_entropy ignore_index", function() sm.nn.cross_entropy(finite, sparse, { ignore_index = 0.5 }) end)
    print("PASS " .. scores:device() .. " masked cross-entropy reductions, bounds, gradients, and JIT")
end

local compiled = sm.jit(sm.nn.cross_entropy)
local selected = sm.indices({ 2 })
check.tensor(compiled(large, selected), {}, { 1 + math.log(1 + math.exp(-1)) }, 1e-6)
check.fails("class out of range", function() compiled(large, sm.indices({ 3 })) end)
local pending = compiled(logits, targets)
targets:set_(2, 1)
check.fails("saved input 2 was modified in place", function() pending:backward() end)

local offset_logits = sm.tensor({
    99, 99, 99,
    10000, 10000, 9999,
    -10000, -10001, -10020,
    -math.huge, -0.125, -1e30,
}, { 4, 3 }):slice(1, 2, 4):requires_grad_()
local dense_labels = sm.indices({ 99LL, 2LL, 1LL, 2LL }, nil, { dtype = "int64" }):slice(1, 2, 4)
local fused_loss, reference_loss = sm.nn.cross_entropy(offset_logits, dense_labels), compiled(offset_logits, dense_labels)
check.tensor(fused_loss, {}, { reference_loss:get() }, 1e-6)
local function gradient(fn, scores, labels)
    return sm.grad(function(x) return fn(x, labels) end)(scores)
end
local fused_gradient = gradient(sm.nn.cross_entropy, offset_logits, dense_labels)
local reference_gradient = gradient(compiled, offset_logits, dense_labels)
for row = 1, 3 do
    for col = 1, 3 do
        assert(math.abs(fused_gradient:get(row, col) - reference_gradient:get(row, col)) <= 2e-7,
            "cross_entropy gradient disagrees with its composition")
    end
end
check.gradient(function(x) return sm.nn.cross_entropy(x, sm.indices({ 1, 2 })) end,
    { sm.tensor({ 1, 0.2, -0.5, 1.5 }, { 2, 2 }) })

for _, label in ipairs({ -1LL, 4294967297LL, 9223372036854775807LL }) do
    check.fails("class out of range", function()
        sm.nn.cross_entropy(large, sm.indices({ label }, nil, { dtype = "int64" }))
    end)
end
for _, values in ipairs({ { 0 / 0, 1 }, { math.huge, 1 }, { -math.huge, -math.huge } }) do
    local scores = sm.tensor(values, { 1, 2 })
    local actual, expected = sm.nn.cross_entropy(scores, selected):get(), compiled(scores, selected):get()
    assert(actual ~= actual and expected ~= expected, "cross_entropy changed non-finite logits behavior")
end

local saved_labels = sm.nn.cross_entropy(offset_logits, dense_labels)
dense_labels:set_(3, 1)
check.fails("saved input 2 was modified in place", function() saved_labels:backward() end)
local saved_scores = sm.nn.cross_entropy(offset_logits, dense_labels)
sm.no_grad(function() offset_logits:set_(0, 1, 1) end)
check.fails("saved input 1 was modified in place", function() saved_scores:backward() end)

do
    local values = {}
    for i = 1, 4 * 20 do values[i] = (i * 7 % 19 - 9) / 3 end
    local raw = sm.tensor(values, { 4, 20 }, { device = "cpu" })
    local wide = raw:cast("bfloat16"):cast("float32"):requires_grad_()
    local bf = raw:cast("bfloat16"):requires_grad_()
    local labels = sm.indices({ 1, 7, 20, 3 }, nil, { device = "cpu" })
    local bf_loss = sm.nn.cross_entropy(bf, labels)
    local wide_loss = sm.nn.cross_entropy(wide, labels)
    assert(bf_loss:dtype() == "float32")
    check.tensor(bf_loss, {}, { wide_loss:get() }, 1e-6)
    bf_loss:backward()
    wide_loss:backward()
    assert(bf.grad and bf.grad:dtype() == "float32")
    assert((bf.grad - wide.grad):abs():max():get() <= 1e-5,
        "CPU BF16 cross_entropy gradient differs from widened FP32 path")
end

if large:device() == "cuda" then
    local compiler = require("snowmoon.backend.cuda.compiler")
    for _, classes in ipairs({ 33, 65, 128, 129, 1025 }) do
        local values = {}
        for i = 1, 5 * classes do values[i] = (i % 13 - 6) / 3 end
        local scores = sm.tensor(values, { 5, classes })
        local labels = sm.indices({ 1, classes, 1, 2, classes })
        local enqueue, kernel = compiler.enqueue, nil
        compiler.enqueue = function(name, ...)
            if name == "sm_cross_entropy_rows" or name == "sm_cross_entropy_forward" then kernel = name end
            return enqueue(name, ...)
        end
        local ok, loss = pcall(sm.nn.cross_entropy, scores, labels)
        compiler.enqueue = enqueue
        assert(ok, loss)
        local expected
        if classes <= 128 then
            expected = "sm_cross_entropy_rows"
        elseif classes <= 1024 then
            expected = "sm_cross_entropy_forward"
        end
        assert(kernel == expected, "unexpected cross_entropy kernel for " .. classes .. " classes")
        check.tensor(loss, {}, { compiled(scores, labels):get() }, 1e-6)
        local actual_grad = gradient(sm.nn.cross_entropy, scores, labels)
        local expected_grad = gradient(compiled, scores, labels)
        assert((actual_grad - expected_grad):abs():max():get() <= 2e-7,
            "cross_entropy gradient disagreement at " .. classes .. " classes")
        if classes <= 1024 then
            local direction_values = {}
            for i = 1, 5 * classes do direction_values[i] = ((i * 7) % 11 - 5) / 4 end
            local direction = sm.tensor(direction_values, { 5, classes })
            local value, tangent = sm.jvp(compiled, { scores, labels }, { direction, false })
            local reference_value, reference_tangent =
                sm.jvp(sm.nn.cross_entropy, { scores, labels }, { direction, false })
            check.tensor(value, {}, { reference_value:get() }, 1e-6)
            assert(math.abs(tangent:get() - reference_tangent:get()) <= 2e-5,
                "cross_entropy JVP disagreement at " .. classes .. " classes")
            local function objective(x) return compiled(x, labels) end
            local function reference_objective(x) return sm.nn.cross_entropy(x, labels) end
            local gradient_value, hvp = sm.jvp(sm.grad(objective), { scores }, { direction })
            local reference_gradient, reference_hvp =
                sm.jvp(sm.grad(reference_objective), { scores }, { direction })
            assert((gradient_value - reference_gradient):abs():max():get() <= 2e-7,
                "cross_entropy gradient JVP mismatch at " .. classes .. " classes")
            assert((hvp - reference_hvp):abs():max():get() <= 2e-6,
                "cross_entropy higher-order mismatch at " .. classes .. " classes")
        end
        local bf_scores = scores:cast("bfloat16"):requires_grad_()
        local bf_loss = sm.nn.cross_entropy(bf_scores, labels)
        assert(bf_loss:dtype() == "float32")
        local wide_scores = scores:cast("bfloat16"):cast("float32"):requires_grad_()
        local wide_loss = sm.nn.cross_entropy(wide_scores, labels)
        check.tensor(bf_loss, {}, { wide_loss:get() }, 1e-6)
        bf_loss:backward()
        wide_loss:backward()
        assert(bf_scores.grad and bf_scores.grad:dtype() == "float32")
        assert((bf_scores.grad - wide_scores.grad):abs():max():get() <= 2e-6,
            "BF16 cross_entropy gradient disagreement at " .. classes .. " classes")
        labels:set_(classes + 1, 5)
        check.fails("class out of range", function() sm.nn.cross_entropy(scores, labels) end)
    end
end
