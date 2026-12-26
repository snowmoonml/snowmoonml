-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local dropout = require("snowmoon.ops.composites.dropout")

local alpha = 1.7580993408473766
local function expected_alpha(input, probability, key, mask_shape)
    local ones = sm.ones(mask_shape or input:shape())
    local mask = dropout(ones, probability, key) * (1 - probability)
    if input:dtype() == "float64" then mask = mask:cast("float64") end
    local a = 1 / math.sqrt((alpha * alpha * probability + 1) * (1 - probability))
    local wide = input:dtype() == "bfloat16" and input:cast("float32") or input
    local result = wide * (mask * a) + ((mask - 1) * (alpha * a) + alpha * a * probability)
    if input:dtype() == "bfloat16" then result = result:cast("bfloat16") end
    return result
end

local input = sm.tensor({ 1, -2, 3, -4, 5, -6, 7, -8 }, { 2, 4 })
local key = sm.random.key(17)
local probability = 0.25
local layer = sm.nn.AlphaDropout(probability, { generator = sm.random.generator(42) })
local expected = expected_alpha(input, probability, key)
check.tensor(layer(input, key), { 2, 4 }, expected:to_table({ flat = true }), 1e-5)
local functional = sm.nn.alpha_dropout(input, probability, key)
check.tensor(functional, { 2, 4 }, expected:to_table({ flat = true }), 1e-5)
check.tensor(sm.nn.functional.alpha_dropout(input, probability, key), { 2, 4 },
    expected:to_table({ flat = true }), 1e-5)
local before = layer.generator:state_dict().block_low
check.tensor(layer(input, key), { 2, 4 }, expected:to_table({ flat = true }), 1e-5)
assert(layer.generator:state_dict().block_low == before)
layer:eval()
assert(layer(input, key) == input)
assert(layer.generator:state_dict().block_low == before)
layer:train()
local state_before = layer.generator:state_dict().block_low
local trained = layer(input)
assert(not rawequal(trained, input) and layer.generator:state_dict().block_low > state_before)
assert(sm.nn.AlphaDropout(0, { seed = 1 })(input, key) == input)
local leaf = input:clone():requires_grad_()
local output = layer(leaf, key)
output:sum():backward()
local ones = sm.ones(input:shape())
local mask = dropout(ones, probability, key) * (1 - probability)
local a = 1 / math.sqrt((alpha * alpha * probability + 1) * (1 - probability))
check.tensor(leaf.grad, { 2, 4 }, (mask * a):to_table({ flat = true }), 1e-5)
local double = input:cast("float64")
check.tensor(layer(double, key), { 2, 4 },
    expected_alpha(double, probability, key):to_table({ flat = true }), 1e-10)
local narrow = input:cast("bfloat16")
local bf = layer(narrow, key)
assert(bf:dtype() == "bfloat16")
check.tensor(bf, { 2, 4 },
    expected_alpha(narrow, probability, key):to_table({ flat = true }), 1e-2)
local empty = sm.tensor({}, { 2, 0 })
assert(layer(empty, key) == empty)
local feature = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }, { 2, 3, 2 })
local feature_key = sm.random.key(23)
local feature_layer = sm.nn.FeatureAlphaDropout(probability, { seed = 9 })
local feature_expected = expected_alpha(feature, probability, feature_key, { 2, 1, 2 })
check.tensor(feature_layer(feature, feature_key), { 2, 3, 2 },
    feature_expected:to_table({ flat = true }), 1e-5)
check.tensor(sm.nn.feature_alpha_dropout(feature, probability, feature_key), { 2, 3, 2 },
    feature_expected:to_table({ flat = true }), 1e-5)
check.tensor(sm.nn.functional.feature_alpha_dropout(feature, probability, feature_key), { 2, 3, 2 },
    feature_expected:to_table({ flat = true }), 1e-5)
local dropped = feature_layer(feature, feature_key)
local factor = 1 / math.sqrt((alpha * alpha * probability + 1) * (1 - probability))
local dropped_constant = -alpha * factor * (1 - probability)
for batch = 1, 2 do
    for channel = 1, 2 do
        local branch
        for time = 1, 3 do
            local value = dropped:get(batch, time, channel)
            local is_dropped = math.abs(value - dropped_constant) < 1e-5
            if branch == nil then branch = is_dropped else assert(branch == is_dropped) end
            if not is_dropped then
                assert(math.abs(value - (feature:get(batch, time, channel) * factor
                    + alpha * factor * probability)) < 1e-5)
            end
        end
    end
end
local feature_grad_input = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }):requires_grad_()
local feature_output = feature_layer(feature_grad_input, feature_key)
feature_output:sum():backward()
assert(feature_grad_input.grad:shape()[1] == 2 and feature_grad_input.grad:shape()[2] == 3)
check.fails("alpha_dropout probability must be in [0, 1)", function()
    sm.nn.alpha_dropout(input, 1, key)
end)
check.fails("AlphaDropout probability must be in [0, 1)", function() sm.nn.AlphaDropout(1) end)
check.fails("at least two dimensions", function()
    sm.nn.feature_alpha_dropout(sm.tensor({ 1, 2 }, { 2 }), 0.2, key)
end)
check.fails("at least two dimensions", function() sm.nn.FeatureAlphaDropout(0.2)(sm.tensor({ 1, 2 }, { 2 })) end)
check.fails("expects a float32, float64, or bfloat16 tensor", function()
    sm.nn.alpha_dropout(sm.indices({ 1, 2 }, { 2 }), 0.2, key)
end)
check.fails("requires a random generator, key, or seed", function()
    sm.nn.alpha_dropout(input, 0.2, nil)
end)
check.fails("expects a random generator or key", function() layer(input, 7) end)
check.fails("either seed or generator", function()
    sm.nn.AlphaDropout(0.2, { seed = 1, generator = sm.random.generator(2) })
end)
check.fails("generator must be a random generator", function()
    sm.nn.AlphaDropout(0.2, { generator = key })
end)
check.fails("unknown AlphaDropout option: extra", function()
    sm.nn.AlphaDropout(0.2, { extra = true })
end)
check.fails("unknown FeatureAlphaDropout option: extra", function()
    sm.nn.FeatureAlphaDropout(0.2, { extra = true })
end)
print("PASS AlphaDropout/FeatureAlphaDropout formula, keyed/generator parity, gradient, dtypes, and validation")
