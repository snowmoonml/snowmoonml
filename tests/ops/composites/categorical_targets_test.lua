-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function confident_targets(tensor, ids)
    local ce = sm.nn.cross_entropy
    local compiled = sm.jit(function(scores, targets, weights)
        return ce(scores, targets, { sample_weight = weights, reduction = "sum" })
    end)
    local weights = tensor({ 81 })
    for _, classes in ipairs({ 2, 129, 1025 }) do
        local shape = { 1, classes }
        local hard, probabilities = ids({ classes }), {}
        local values, gradient = {}, {}
        for index = 1, classes do
            values[index], probabilities[index], gradient[index] = -math.huge, 0, 0
        end
        values[classes], probabilities[classes] = 0, 1
        local one_hot = tensor(probabilities, shape)
        for _, gap in ipairs({ 12.75, 20, 40 }) do
            local tail = math.exp(-gap)
            -- log(1 + tail) using a series that keeps the 40-point tail.
            local expected = 81 * tail * (1 - tail / 2 + tail^2 / 3)
            local derivative = 81 * tail / (1 + tail)
            values[1], gradient[1], gradient[classes] = -gap, derivative, -derivative
            local tolerance = expected * 3e-6
            for _, target in ipairs({ hard, one_hot }) do
                local scores = tensor(values, shape):requires_grad_()
                local loss = ce(scores, target, { sample_weight = weights, reduction = "sum" })
                check.tensor(loss, {}, { expected }, tolerance)
                loss:backward()
                check.tensor(scores.grad:to("cpu"), shape, gradient, tolerance)
                if classes == 2 then
                    scores:zero_grad()
                    local replayed = compiled(scores, target, weights)
                    check.tensor(replayed, {}, { expected }, tolerance)
                    replayed:backward()
                    check.tensor(scores.grad:to("cpu"), shape, gradient, tolerance)
                end
            end
        end
    end
end

local function weighted_targets(tensor, ids)
    local ce = sm.nn.cross_entropy
    local a, b = math.log(4 / 3), math.log(4)
    local shape = { 2, 2 }
    local scores = tensor({ math.log(3), 0, math.log(3), 0 }, shape)
    local labels = ids({ 1, 2 })
    local one_hot = tensor({ 1, 0, 0, 1 }, shape)
    local class = tensor({ 2, 99, 4, 99 }, shape):select(2, 1)
    local sample = tensor({ 0.25, 0.5 })
    local total = 0.5 * a + 2 * b
    local options = { class_weight = class, sample_weight = sample }

    for _, target in ipairs({ labels, one_hot }) do
        for _, mode in ipairs({ "weight_sum", "active_count" }) do
            local input = scores:clone():requires_grad_()
            local denominator = mode == "weight_sum" and 2.5 or 2
            options.normalization = mode
            local loss = ce(input, target, options)
            check.tensor(loss, {}, { total / denominator }, 2e-6)
            loss:backward()
            check.tensor(input.grad, shape,
                { -0.125 / denominator, 0.125 / denominator, 1.5 / denominator, -1.5 / denominator }, 2e-6)
        end
    end

    check.tensor(ce(scores, labels, { class_weight = class * 10, sample_weight = sample }),
        {}, { total / 2.5 }, 2e-6)
    check.tensor(ce(scores, labels, { class_weight = class * 10, sample_weight = sample, normalization = "active_count" }),
        {}, { total * 5 }, 2e-6)
    check.tensor(ce(scores, labels, { class_weight = class, sample_weight = sample, reduction = "none" }),
        { 2 }, { 0.5 * a, 2 * b }, 2e-6)
    check.tensor(ce(scores, labels, { class_weight = class, sample_weight = sample, reduction = "sum" }),
        {}, { total }, 2e-6)
    check.tensor(ce(scores, labels, { sample_weight = sample }), {}, { (0.25 * a + 0.5 * b) / 0.75 }, 2e-6)
    check.tensor(ce(scores:transpose(1, 2), one_hot:transpose(1, 2),
        { axis = 1, class_weight = class, sample_weight = sample }), {}, { total / 2.5 }, 2e-6)

    local soft = tensor({ 0.25, 0.75, 0.5, 0.5 }, shape)
    local weighted_soft_sum = (0.5 * a + 3 * b) * 0.25 + (a + 2 * b) * 0.5
    check.tensor(ce(scores, soft, { class_weight = class, sample_weight = sample }),
        {}, { weighted_soft_sum / 2.375 }, 2e-6)
    check.gradient(function(x, y)
        return ce(x, y, { class_weight = class, sample_weight = sample })
    end, { scores, soft })

    for _, smoothing in ipairs({ 0, 0.25, 1 }) do
        local first, second = 1 - smoothing * 0.5, smoothing * 0.5
        local numerator = (2 * first * a + 4 * second * b) * 0.25 + (2 * second * a + 4 * first * b) * 0.5
        local mass = (2 * first + 4 * second) * 0.25 + (2 * second + 4 * first) * 0.5
        local opts = { class_weight = class, sample_weight = sample, label_smoothing = smoothing }
        check.tensor(ce(scores, labels, opts), {}, { numerator / mass }, 2e-6)
        check.tensor(ce(scores, one_hot, opts), {}, { numerator / mass }, 2e-6)
    end
    check.tensor(ce(scores, labels, { class_weight = class, label_smoothing = 1 }), {}, { (a + 2 * b) / 3 }, 2e-6)
    check.fails("class out of range", function()
        ce(scores, ids({ 1, 3 }), { class_weight = class, label_smoothing = 1 })
    end)

    local masked_scores = tensor({ 0, 0, 0 / 0, math.huge, 0 / 0, math.huge }, { 3, 2 }):requires_grad_()
    local masked_labels = ids({ 1, -100, 2 })
    local masked_weight = tensor({ 0.125, 9, 0 })
    local opts = { ignore_index = -100, class_weight = class, sample_weight = masked_weight }
    check.tensor(ce(masked_scores, masked_labels, opts), {}, { math.log(2) }, 2e-6)
    opts.normalization = "active_count"
    local mask_loss = ce(masked_scores, masked_labels, opts)
    check.tensor(mask_loss, {}, { math.log(2) / 8 }, 2e-6)
    mask_loss:backward()
    check.tensor(masked_scores.grad, { 3, 2 }, { -0.0625, 0.0625, 0, 0, 0, 0 })

    local zeros = tensor({ 0, 0 })
    for _, target in ipairs({ labels, one_hot }) do
        local tracked = scores:clone():requires_grad_()
        local zero_loss = ce(tracked, target, { class_weight = zeros })
        check.tensor(zero_loss, {}, { 0 })
        zero_loss:backward()
        check.tensor(tracked.grad, shape, { 0, 0, 0, 0 })
    end
    check.tensor(ce(scores, labels, { class_weight = class, mask = zeros }), {}, { 0 })

    local traced = sm.jit(function(x, y, w, s)
        return ce(x, y, { class_weight = w, sample_weight = s })
    end)
    for _, target in ipairs({ labels, one_hot }) do
        local input = scores:clone():requires_grad_()
        local fixed_class = class:clone():requires_grad_()
        local fixed_sample = sample:clone():requires_grad_()
        local loss = traced(input, target, fixed_class, fixed_sample)
        check.tensor(loss, {}, { total / 2.5 }, 2e-6)
        loss:backward()
        check.tensor(input.grad, shape, { -0.05, 0.05, 0.6, -0.6 }, 2e-6)
        assert(fixed_class.grad == nil and fixed_sample.grad == nil)
        check.tensor(traced(scores, target, class, tensor({ 0, 1 })), {}, { b }, 2e-6)
    end
    local half = ce(scores:cast("bfloat16"), labels,
        { class_weight = class:cast("bfloat16"), sample_weight = sample:cast("bfloat16") })
    assert(half:dtype() == "float32")
    check.tensor(half, {}, { total / 2.5 }, 0.002)
    check.fails("cross_entropy class_weight", function() ce(scores, labels, { class_weight = tensor({ 1 }) }) end)
    check.fails("cross_entropy sample_weight", function() ce(scores, labels, { sample_weight = 1 }) end)
    check.fails("cross_entropy normalization", function() ce(scores, labels, { normalization = "sum" }) end)
end

return function(device)
    local function tensor(values, shape)
        return sm.tensor(values, shape, { device = device })
    end
    local function ids(values)
        return sm.indices(values, nil, { device = device })
    end
    local ce = sm.nn.cross_entropy
    local logits = tensor({ 0, math.log(3), math.log(3), 0 }, { 2, 2 })
    local targets = tensor({ 0.25, 0.75, 0, 1 }, { 2, 2 })
    local labels = ids({ 2, 2 })
    local one_hot = tensor({ 0, 1, 0, 1 }, { 2, 2 })
    local h = -(0.25 * math.log(0.25) + 0.75 * math.log(0.75))
    check.tensor(ce(logits, targets, { reduction = "none", validate_targets = true }), { 2 }, { h, math.log(4) }, 1e-6)
    check.tensor(ce(logits:transpose(1, 2), targets:transpose(1, 2), { axis = 1, reduction = "sum" }),
        {}, { h + math.log(4) }, 1e-6)
    assert(ce(logits:cast("bfloat16"), targets:cast("bfloat16")):dtype() == "float32")
    for _, smoothing in ipairs({ 0, 0.2, 1 }) do
        local opts = { label_smoothing = smoothing }
        assert(math.abs(ce(logits, labels, opts):get() - ce(logits, one_hot, opts):get()) < 1e-6)
    end
    check.fails("class out of range", function() ce(logits, ids({ 3, 1 }), { label_smoothing = 1 }) end)
    check.fails("ignore_index applies only", function() ce(logits, targets, { ignore_index = 0 }) end)
    check.fails("sum to one", function() ce(logits, targets * 0.5, { validate_targets = true }) end)
    check.fails("label_smoothing", function() ce(logits, labels, { label_smoothing = 0 / 0 }) end)

    local padding = tensor({ 0, -math.huge, 0 / 0, math.huge }, { 2, 2 }):requires_grad_()
    local padded = tensor({ 1, 0, 0 / 0, 3 }, { 2, 2 })
    local mask = sm.tensor({ true, false }, nil, { device = device, dtype = "bool" })
    local masked = ce(padding, padded, { mask = mask, validate_targets = true })
    check.tensor(masked, {}, { 0 })
    masked:backward()
    check.tensor(padding.grad, { 2, 2 }, { 0, 0, 0, 0 })
    local constant_target = tensor({ 1, 0 }):requires_grad_()
    local infinite_loss = ce(tensor({ 0, -math.huge }), constant_target, { label_smoothing = 1 })
    assert(infinite_loss:get() == math.huge)
    infinite_loss:backward()
    check.tensor(constant_target.grad, { 2 }, { 0, 0 })

    check.gradient(function(x, y) return ce(x, y, { label_smoothing = 0.2, reduction = "none" }) end,
        { logits, targets })
    check.gradient(function(x) return ce(x, labels, { label_smoothing = 0.2 }) end, { logits })
    local compiled = sm.jit(function(x, y) return ce(x, y, { label_smoothing = 0.2 }) end)
    check.tensor(compiled(logits, targets), {}, { ce(logits, targets, { label_smoothing = 0.2 }):get() }, 1e-6)
    weighted_targets(tensor, ids)
    confident_targets(tensor, ids)
    print("PASS " .. device .. " categorical targets, weighting, normalization, masks, BF16, JIT, and gradients")
end
