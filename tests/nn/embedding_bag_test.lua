-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }
local function floats(values, shape)
    return sm.tensor(values, shape, options)
end
local function indices(values, shape, dtype)
    return sm.indices(values, shape, { device = device, dtype = dtype })
end

local weight = floats({ 1, 3, -5, 9, -2, 4, 6, 10 }, { 2, 4 }):transpose(1, 2):detach():requires_grad_()
local layer = sm.nn.EmbeddingBag(4, 2, { weight = weight, padding_index = 0 })
assert(layer.weight == weight and #layer:parameters() == 1)
local ids = indices({ 1, 99, 0, 99, 2, 99, 1, 99, 0, 99, 3, 99, 3, 99 }, { 7, 2 }):select(2, 1)
local offsets = indices({ 0, 99, 3, 99, 3, 99, 4, 99, 5, 99, 7, 99 }, { 6, 2 }, "int32"):select(2, 1)
local upstream = floats({ 1, 7, 3, 9, -2, 2, 8, -1, 11, 1 }, { 2, 5 }):transpose(1, 2)
local mean = { 2, 1, 0, 0, 1, -2, 0, 0, -5, 6 }
local output = layer(ids, offsets)
check.tensor(output, { 5, 2 }, mean)
output:backward(upstream)
check.tensor(weight.grad, { 4, 2 }, { 3.5, 0, 0.5, 1, -2, 1, 0, 0 })

weight:zero_grad()
local nan = 0 / 0
local samples = floats({ 2, nan, -1, 0.5, nan, 3, -2 }):requires_grad_()
local sum_options = { padding_index = 0, mode = "sum", per_sample_weights = samples }
local weighted = sm.nn.embedding_bag(weight, ids, offsets, sum_options)
local weighted_values = { -1, -8, 0, 0, 0.5, -1, 0, 0, -5, 6 }
check.tensor(weighted, { 5, 2 }, weighted_values)
weighted:backward(upstream)
check.tensor(weight.grad, { 4, 2 }, { 3.5, 3.5, -1, -2, -2, 1, 0, 0 })
check.tensor(samples.grad, { 7 }, { -3, 0, 11, 5, 0, 16, 16 })
local compiled_weighted = sm.jit(function(w, i, o, s)
    return sm.nn.embedding_bag(w, i, o, { padding_index = 0, mode = "sum", per_sample_weights = s })
end)
samples:zero_grad()
local sample_only = compiled_weighted(weight:detach(), ids, offsets, samples)
check.tensor(sample_only, { 5, 2 }, weighted_values)
sample_only:backward(upstream)
check.tensor(samples.grad, { 7 }, { -3, 0, 11, 5, 0, 16, 16 })

local compiled = sm.jit(function(w, i, o) return sm.nn.embedding_bag(w, i, o, { padding_index = 0 }) end)
check.tensor(compiled(weight, ids, offsets), { 5, 2 }, mean)
check.tensor(compiled(weight, ids, indices({ 0, 0, 4, 4, 4, 7 })), { 5, 2 },
    { 0, 0, 5 / 3, 0, 0, 0, 0, 0, -5, 6 }, 1e-6)
check.fails("offsets", function() compiled(weight, ids, indices({ 0, 3, 2, 5, 5, 7 })) end)
check.fails("offsets", function() layer(ids, indices({ 1, 7 })) end)
check.fails("offsets", function() layer(ids, indices({ 0, 9007199254740993LL })) end)
check.fails("offsets", function() layer(ids, indices({ 0, 6 })) end)
check.fails("ID out of range", function() layer(indices({ -1 }), indices({ 0, 1 })) end)
check.fails("ID out of range", function() layer(indices({ 9007199254740993LL }), indices({ 0, 1 })) end)
check.fails("ID out of range", function() sm.nn.embedding_bag(weight, indices({ 0 }), indices({ 0, 1 })) end)
check.fails("flat int32 or int64 ID", function() layer(floats({ 1 }), indices({ 0, 1 })) end)
check.fails("offsets", function() layer(indices({}), indices({})) end)
check.fails("sum mode", function() layer(ids, offsets, samples) end)
check.fails("one value per ID", function()
    sm.nn.embedding_bag(weight, ids, offsets, { mode = "sum", per_sample_weights = floats({ 1 }) })
end)

weight:zero_grad()
local empty = layer(indices({}), indices({ 0, 0, 0 }))
check.tensor(empty, { 2, 2 }, { 0, 0, 0, 0 })
empty:sum():backward()
check.tensor(weight.grad, { 4, 2 }, { 0, 0, 0, 0, 0, 0, 0, 0 })
check.tensor(layer(indices({}), indices({ 0 })), { 0, 2 }, {})
check.fails("offsets", function() layer(indices({}), indices({ 1 })) end)
check.fails("offsets", function() layer(indices({ 1 }), indices({ 0 })) end)

local changed = indices({ 0, 1, 2 })
local saved = layer(indices({ 1, 2 }), changed)
changed:set_(0, 2)
check.fails("modified in place", function() saved:sum():backward() end)

local checked_ids = indices({ 1, 1, 2 }, nil, "int32")
local boundaries = indices({ 0, 1, 3 })
check.gradient(function(w, s)
    return sm.nn.embedding_bag(w, checked_ids, boundaries, { mode = "sum", per_sample_weights = s })
end, { weight:detach(), floats({ -0.25, 0, 1.25 }) })

local hot_ids, hot_offsets = {}, { 0 }
for bag = 1, 33 do
    for _ = 1, 8 do hot_ids[#hot_ids + 1] = bag % 2 + 1 end
    hot_offsets[#hot_offsets + 1] = #hot_ids
end
weight:zero_grad()
local hot = layer(indices(hot_ids), indices(hot_offsets))
hot:sum():backward()
check.tensor(weight.grad, { 4, 2 }, { 16, 16, 17, 17, 0, 0, 0, 0 })

print("PASS " .. device .. " EmbeddingBag sum/mean, weighted gradients, empty and padded bags, offset validation, and JIT")
