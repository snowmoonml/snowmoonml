-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local init = sm.nn.init
local device = arg[1] or "cpu"
local key = sm.random.key(18446744073709551557ULL)
local placement = { device = device }

local function matches(actual, expected, tolerance)
    check.tensor(actual:to("cpu"), expected:shape(), expected:to_table({ flat = true }), tolerance)
end

local shape = { 3, 5 }
local uniform = sm.rand(shape, key, placement) * 2 - 1
local normal = sm.randn(shape, key, placement)
matches(init.xavier_uniform(shape, { source = key, device = device }), uniform * math.sqrt(6 / 8))
matches(init.xavier_normal(shape, { source = key, device = device, gain = 0.5 }), normal * (0.5 * math.sqrt(2 / 8)))
matches(init.kaiming_uniform(shape, { source = key, device = device }), uniform * math.sqrt(6 / 5))
matches(init.kaiming_normal(shape, { source = key, device = device, mode = "fan_out" }), normal * math.sqrt(2 / 3))
matches(init.kaiming_normal(shape, { source = key, device = device, fan_in = 11 }), normal * math.sqrt(2 / 11))
local conv_shape = { 4, 3, 2, 5 }
local conv_normal = sm.randn(conv_shape, key, placement)
matches(init.xavier_normal(conv_shape, { source = key, device = device, in_axis = 4, out_axis = 1 }),
    conv_normal * math.sqrt(2 / 54))
matches(init.kaiming_normal(conv_shape, { source = key, device = device, in_axis = 4, mode = "fan_out", fan_out = 12 }),
    conv_normal * math.sqrt(2 / 12))
assert(init.calculate_gain("linear") == 1 and init.calculate_gain("relu") == math.sqrt(2))
assert(init.calculate_gain("tanh") == 5 / 3 and init.calculate_gain("leaky_relu", 1) == 1)

local rng = sm.random.generator(17)
local first = init.xavier_uniform(shape, { device = device, source = rng })
matches(first, init.xavier_uniform(shape, { device = device, seed = 17 }))
assert(rng:state_dict().block_low == 4)
local saved = rng:state_dict()
local second = init.xavier_uniform(shape, { device = device, source = rng })
assert((first - second):abs():max():get() > 0)
local restored = sm.random.generator(0):load_state_dict(saved)
matches(init.xavier_uniform(shape, { device = device, source = restored }), second)
local empty = init.orthogonal({ 2, 0, 3 }, { device = device, dtype = "bfloat16", source = rng })
assert(empty:dtype() == "bfloat16" and empty:device() == device and rng:state_dict().block_low == 8)
check.tensor(empty, { 2, 0, 3 }, {})

local weights = init.xavier_uniform({ 3, 5 }, { device = device, seed = 17, requires_grad = true })
local layer = sm.nn.Linear(5, 3, { weight = weights, bias = false })
assert(layer.weight == weights and weights:requires_grad())
local reference = init.kaiming_uniform({ 3, 5 }, { device = device, seed = 9 })
assert(init.kaiming_uniform_(layer.weight, { seed = 9 }) == weights and weights:requires_grad())
assert(weights:version() == 1)
matches(weights, reference)
layer(sm.ones({ 1, 5 }, placement)):sum():backward()
matches(weights.grad, sm.ones({ 3, 5 }, placement))
local old_loss = (weights * weights):sum()
init.xavier_normal_(weights, { seed = 17 })
check.fails("modified in place", function() old_loss:backward() end)

local base = sm.zeros({ 5, 4 }, placement)
local view = base:slice(2, 2, 4):transpose(1, 2)
init.xavier_uniform_(view, { seed = 17 })
matches(view, first)
assert(base:version() == view:version() and base:version() == 1)
check.tensor(base:select(2, 1), { 5 }, { 0, 0, 0, 0, 0 })
check.fails("overlapping", function()
    init.xavier_normal_(sm.zeros({ 1, 5 }, placement):expand({ 3, 5 }), { source = rng })
end)
check.fails("distinct", function() init.kaiming_uniform(shape, { source = rng, in_axis = 1 }) end)
check.fails("positive exact integer", function() init.xavier_normal(shape, { source = rng, fan_in = 0 }) end)
check.fails("mode", function() init.kaiming_normal(shape, { source = rng, mode = "average" }) end)
check.fails("accepts either seed or source", function() init.xavier_uniform(shape, { seed = 17, source = rng }) end)
assert(rng:state_dict().block_low == 8)

local bf16 = init.xavier_uniform(shape, { seed = 17, device = device, dtype = "bfloat16" })
assert(bf16:dtype() == "bfloat16" and not bf16:requires_grad())
matches(bf16, first:cast("bfloat16"))

local function identity_error(matrix, gain)
    local m, n = unpack(matrix:shape())
    local transpose = matrix:transpose(1, 2)
    local gram = m >= n and transpose:matmul(matrix) or matrix:matmul(transpose)
    local eye = sm.zeros(gram:shape(), { device = matrix:device() })
    for i = 1, math.min(m, n) do eye:set_(gain * gain, i, i) end
    return (gram - eye):abs():max():get()
end

for _, rectangle in ipairs({ { 5, 3 }, { 3, 5 }, { 4, 4 }, { 1, 1 }, { 96, 64 } }) do
    local matrix = init.orthogonal(rectangle, { gain = 1.5, device = device, seed = 17 })
    assert(identity_error(matrix, 1.5) <= 2e-6)
    matches(matrix, init.orthogonal(rectangle, { gain = 1.5, seed = 17 }))
end
local batch = init.orthogonal({ 2, 3, 4 }, { row_axis = 2, device = device, seed = 17 })
local flat = batch:transpose(1, 2):clone({ memory_format = "contiguous" }):reshape({ 3, 8 })
assert(identity_error(flat, 1) <= 2e-6)
local square = sm.zeros({ 4, 4 }, placement)
assert(init.orthogonal_(square, { seed = 17 }) == square and square:version() == 1)
assert(identity_error(square, 1) <= 2e-6)
-- LibTorch 2.9.1 double QR with positive R diagonal from the same FP32 Gaussian input.
check.tensor(init.orthogonal({ 3, 2 }, { seed = 17, device = device }), { 3, 2 },
    { -0.274284929, -0.830778122, 0.888161838, -0.0257525295, 0.368695438, -0.556007683 }, 2e-7)

if device == "cpu" then
    local sample = init.kaiming_normal({ 256, 256 }, { seed = 1729 })
    assert(math.abs(sample:mean():get()) < 0.001)
    assert(math.abs(sample:var():get() / (2 / 256) - 1) < 0.025)
end

print("PASS " .. device .. " Xavier and Kaiming scales, fan axes, seeded replay, in-place guards, BF16, and orthogonality")
