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

do
    -- Forward-mode over unweighted mean bags, weighted sum bags, and compiled replay.
    local primal = weight:detach()
    local direction = floats({ 0.5, -1, 2, 0, -3, 4, 1, 2 }, { 4, 2 })
    local value, tangent = sm.jvp(function(w)
        return sm.nn.embedding_bag(w, ids, offsets, { padding_index = 0 })
    end, { primal }, { direction })
    check.tensor(value, { 5, 2 }, mean)
    check.tensor(tangent, { 5, 2 }, { 1.25, -0.5, 0, 0, 0.5, -1, 0, 0, -3, 4 })
    local compiled_value, compiled_tangent = sm.jvp(function(w)
        return compiled(w, ids, offsets)
    end, { primal }, { direction })
    check.tensor(compiled_value, { 5, 2 }, mean)
    check.tensor(compiled_tangent, { 5, 2 }, { 1.25, -0.5, 0, 0, 0.5, -1, 0, 0, -3, 4 })

    local w = floats({ 1, 2, 3, 4 }, { 2, 2 }):detach()
    local w_direction = floats({ 1, 0, 0, 1 }, { 2, 2 })
    local w_ids = indices({ 1, 2, 1, 0 })
    local w_offsets = indices({ 0, 3, 4 })
    local s = floats({ 2, -1, 0.5, 0 }):detach()
    local s_direction = floats({ 0.5, 1, -0.5, 0 })
    local weighted_value, weighted_tangent = sm.jvp(function(weight_arg, sample_arg)
        return sm.nn.embedding_bag(weight_arg, w_ids, w_offsets, {
            mode = "sum", padding_index = 0, per_sample_weights = sample_arg,
        })
    end, { w, s }, { w_direction, s_direction })
    check.tensor(weighted_value, { 2, 2 }, { -0.5, 1, 0, 0 }, 1e-6)
    check.tensor(weighted_tangent, { 2, 2 }, { 5.5, 3, 0, 0 }, 1e-6)
end


do
    -- Higher-order reverse through differentiable pooling rules, including
    -- strided ids/offsets, empty bags, padding, and per-sample weights.
    local ids_base = indices({ 1, 99, 2, 99, 0, 99, 3, 99, 1, 99, 2, 99, 1, 99 }, { 7, 2 }):select(2, 1)
    local offsets_base = indices({ 0, 99, 3, 99, 3, 99, 5, 99, 7, 99 }, { 5, 2 }):select(2, 1)
    local higher_weight = floats({ 0.5, -1, 2, 0.25, -0.75, 1.5, 0.3, -0.2 }, { 4, 2 }):detach()
    local weight_direction = floats({ 0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8 }, { 4, 2 })
    local function pooled_mean(w)
        return sm.nn.embedding_bag(w, ids_base, offsets_base, { mode = "mean", padding_index = 0 })
    end
    local function mean_objective(w)
        local value = pooled_mean(w)
        return (value * value):sum()
    end
    local gradient, hvp = sm.jvp(sm.grad(mean_objective), { higher_weight }, { weight_direction })
    local step = 1e-3
    local plus = sm.grad(mean_objective)(higher_weight + step * weight_direction)
    local minus = sm.grad(mean_objective)(higher_weight - step * weight_direction)
    local finite = (plus - minus) / (2 * step)
    assert((hvp - finite):abs():max():get() < 2e-3, "EmbeddingBag mean HVP mismatch")
    local nested = sm.grad(function(w)
        local first = sm.grad(mean_objective)(w)
        return (first * weight_direction):sum()
    end)(higher_weight)
    assert((nested - hvp):abs():max():get() < 2e-5, "EmbeddingBag nested HVP mismatch")

    local samples_higher = floats({ 0.5, -0.2, 0.7, 1.0, -0.4, 0.3, 0.8 }):detach()
    local sample_direction = floats({ 0.2, -0.1, 0.4, -0.3, 0.5, -0.2, 0.6 })
    local function weighted_objective(w, s)
        local value = sm.nn.embedding_bag(w, ids_base, offsets_base, {
            mode = "sum", padding_index = 0, per_sample_weights = s,
        })
        return (value * value):sum()
    end
    local function weight_scope(w)
        return sm.grad(function(w2) return weighted_objective(w2, samples_higher) end)(w)
    end
    local _, weighted_hvp = sm.jvp(weight_scope, { higher_weight }, { weight_direction })
    local weighted_finite = (weight_scope(higher_weight + step * weight_direction)
        - weight_scope(higher_weight - step * weight_direction)) / (2 * step)
    assert((weighted_hvp - weighted_finite):abs():max():get() < 2e-3, "EmbeddingBag weighted weight HVP mismatch")

    local function sample_scope(s)
        return sm.grad(function(s2) return weighted_objective(higher_weight, s2) end)(s)
    end
    local _, sample_hvp = sm.jvp(sample_scope, { samples_higher }, { sample_direction })
    local sample_finite = (sample_scope(samples_higher + step * sample_direction)
        - sample_scope(samples_higher - step * sample_direction)) / (2 * step)
    assert((sample_hvp - sample_finite):abs():max():get() < 2e-3, "EmbeddingBag sample HVP mismatch")

    local function mixed_objective(w)
        local first = sm.grad(function(s) return weighted_objective(w, s) end)(samples_higher)
        return (first * sample_direction):sum()
    end
    local mixed_value, mixed_tangent = sm.jvp(mixed_objective, { higher_weight }, { weight_direction })
    local mixed_finite = (mixed_objective(higher_weight + step * weight_direction):get()
        - mixed_objective(higher_weight - step * weight_direction):get()) / (2 * step)
    assert(mixed_value:get() == mixed_objective(higher_weight):get())
    assert(math.abs(mixed_tangent:get() - mixed_finite) < 3e-3, "EmbeddingBag mixed HVP mismatch")
    assert(mixed_tangent:get() == mixed_tangent:get())
end


do
    local shared_weight = weight:detach():contiguous()
    local mapped_ids = sm.stack({ indices({ 1, 2, 1 }, { 3 }), indices({ 2, 0, 2 }, { 3 }) }, 1)
    local mapped_offsets = sm.stack({ indices({ 0, 2, 3 }, { 3 }), indices({ 0, 1, 3 }, { 3 }) }, 1)
    local mapped_bag = sm.vmap(function(ids_arg, offsets_arg)
        return sm.nn.embedding_bag(shared_weight, ids_arg, offsets_arg, { padding_index = 0, mode = "mean" })
    end, { in_axes = { 1, 1 }, out_axes = 1 })
    local mapped_output = mapped_bag(mapped_ids, mapped_offsets)
    for example = 1, 2 do
        local expected = sm.nn.embedding_bag(shared_weight, mapped_ids:select(1, example),
            mapped_offsets:select(1, example), { padding_index = 0, mode = "mean" })
        check.tensor(mapped_output:select(1, example), { 2, 2 }, expected:to_table({ flat = true }))
    end
    local mapped_samples = floats({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
    local weighted_bag = sm.vmap(function(ids_arg, offsets_arg, samples_arg)
        return sm.nn.embedding_bag(shared_weight, ids_arg, offsets_arg, {
            padding_index = 0, mode = "sum", per_sample_weights = samples_arg,
        })
    end, { in_axes = { 1, 1, 1 }, out_axes = 1 })
    local weighted_output = weighted_bag(mapped_ids, mapped_offsets, mapped_samples)
    for example = 1, 2 do
        local expected = sm.nn.embedding_bag(shared_weight, mapped_ids:select(1, example),
            mapped_offsets:select(1, example), {
                padding_index = 0, mode = "sum", per_sample_weights = mapped_samples:select(1, example),
            })
        check.tensor(weighted_output:select(1, example), { 2, 2 }, expected:to_table({ flat = true }), 1e-6)
    end
    local mapped_weights = sm.stack({ shared_weight, shared_weight * 2 }, 1)
    local weight_bag = sm.vmap(function(weight_arg)
        return sm.nn.embedding_bag(weight_arg, mapped_ids:select(1, 1), mapped_offsets:select(1, 1),
            { padding_index = 0, mode = "sum" })
    end, { in_axes = 1, out_axes = 1 })
    local weight_output = weight_bag(mapped_weights)
    for example = 1, 2 do
        local expected = sm.nn.embedding_bag(mapped_weights:select(1, example), mapped_ids:select(1, 1),
            mapped_offsets:select(1, 1), { padding_index = 0, mode = "sum" })
        check.tensor(weight_output:select(1, example), { 2, 2 }, expected:to_table({ flat = true }), 1e-6)
    end
    local mapped_grad = sm.grad(function(w)
        return sm.vmap(function(ids_arg, offsets_arg)
            return sm.nn.embedding_bag(w, ids_arg, offsets_arg, { padding_index = 0, mode = "sum" })
        end, { in_axes = { 1, 1 }, out_axes = 1 })(mapped_ids, mapped_offsets):sum()
    end)(shared_weight)
    local expected_grad = sm.zeros({ 4, 2 }, { device = device, dtype = "float32" })
    for example = 1, 2 do
        expected_grad = expected_grad + sm.grad(function(w)
            return sm.nn.embedding_bag(w, mapped_ids:select(1, example), mapped_offsets:select(1, example),
                { padding_index = 0, mode = "sum" }):sum()
        end)(shared_weight)
    end
    check.tensor(mapped_grad, { 4, 2 }, expected_grad:to_table({ flat = true }), 1e-6)
end

print("PASS " .. device .. " EmbeddingBag sum/mean, weighted gradients, empty and padded bags, offset validation, forward-mode, higher-order, JIT, and vmap")
