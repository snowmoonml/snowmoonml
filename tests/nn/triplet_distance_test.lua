-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local anchor = sm.tensor({ 0, 0, 1, 2, 3, 4 }, { 3, 2 })
local positive = sm.tensor({ 1, 1, 2, 2, 3, 5 }, { 3, 2 })
local negative = sm.tensor({ 2, 2, 0, 0, 6, 7 }, { 3, 2 })
local function l1(left, right)
    return sm.nn.pairwise_distance(left, right, { p = 1, eps = 0 })
end
local function expected(margin, swap, distance)
    local positive_distance = distance(anchor, positive)
    local negative_distance = distance(anchor, negative)
    if swap then
        negative_distance = sm.minimum(negative_distance, distance(positive, negative))
    end
    local raw = positive_distance - negative_distance + margin
    local clamped = sm.where(raw:gt(0), raw, 0)
    return clamped
end
local options = { margin = 2, swap = false, distance_function = l1, reduction = "none" }
local loss = sm.nn.triplet_margin_with_distance_loss(anchor, positive, negative, options)
check.tensor(loss, { 3 }, expected(2, false, l1):to_table({ flat = true }), 1e-6)
local swapped = sm.triplet_margin_with_distance_loss(anchor, positive, negative, {
    margin = 2, swap = true, distance_function = l1, reduction = "none",
})
check.tensor(swapped, { 3 }, expected(2, true, l1):to_table({ flat = true }), 1e-6)
local mean = sm.nn.TripletMarginWithDistanceLoss({ margin = 2, distance_function = l1 })
check.tensor(mean(anchor, positive, negative), {}, { expected(2, false, l1):mean():get() }, 1e-6)
local sums = sm.nn.functional.triplet_margin_with_distance_loss(anchor, positive, negative, {
    margin = 2, distance_function = l1, reduction = "sum",
})
assert(math.abs(sums:get() - expected(2, false, l1):sum():get()) < 1e-6)
local default_distance = sm.nn.triplet_margin_with_distance_loss(anchor, positive, negative)
local manual_default = expected(1, false, function(left, right)
    return sm.nn.pairwise_distance(left, right)
end):mean()
assert(math.abs(default_distance:get() - manual_default:get()) < 1e-6)
local grads = sm.grad(function(a, p, n)
    return sm.nn.triplet_margin_with_distance_loss(a, p, n, { distance_function = l1, margin = 1 })
end)(anchor, positive, negative)
assert(grads:shape()[1] == 3 and grads:shape()[2] == 2 and grads:isfinite():all():get())
local bf = sm.nn.triplet_margin_with_distance_loss(anchor:cast("bfloat16"), positive:cast("bfloat16"),
    negative:cast("bfloat16"), { distance_function = l1 })
assert(bf:isfinite():all():get())
check.fails("margin must be a positive", function()
    sm.nn.triplet_margin_with_distance_loss(anchor, positive, negative, { margin = 0 })
end)
check.fails("swap must be a boolean", function()
    sm.nn.triplet_margin_with_distance_loss(anchor, positive, negative, { swap = 1 })
end)
check.fails("distance_function must be a function", function()
    sm.nn.triplet_margin_with_distance_loss(anchor, positive, negative, { distance_function = 1 })
end)
check.fails("unknown triplet margin with distance loss option", function()
    sm.nn.triplet_margin_with_distance_loss(anchor, positive, negative, { extra = true })
end)
check.fails("matching ranks", function()
    sm.nn.triplet_margin_with_distance_loss(anchor, positive, sm.ones({ 2 }))
end)
check.fails("distance_function must return a tensor", function()
    sm.nn.triplet_margin_with_distance_loss(anchor, positive, negative, {
        distance_function = function() return 1 end,
    })
end)
check.fails("reduction", function()
    sm.nn.triplet_margin_with_distance_loss(anchor, positive, negative, { reduction = "bad" })
end)
print("PASS TripletMarginWithDistanceLoss default/custom distance, swap, reductions, gradients, BF16, and validation")
