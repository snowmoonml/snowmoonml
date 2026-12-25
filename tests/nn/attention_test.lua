-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local attention_inference = require("snowmoon.ops.composites.attention_inference")
local causal_softmax = require("snowmoon.ops.composites.causal_softmax")
local op = require("snowmoon.ops.registry").call

local function wide_causal_softmax(time)
    local context, divisor = time + 1, math.sqrt(7)
    local values, directions, mask_values = {}, {}, {}
    for i = 1, 3 * time * time do values[i] = ((i * 11) % 31 - 15) / 4 end
    for i = 1, 2 * time * time do directions[i] = ((i * 17) % 29 - 14) / 8 end
    values[time * time + 2] = 0 / 0 -- A future score has no effect on the first query.
    for row = 1, context do
        for col = 1, context do mask_values[#mask_values + 1] = col <= row and 1 or 0 end
    end
    local options = { device = "cuda" }
    local scores = sm.tensor(values, { 3, 1, time, time }, options):slice(1, 2, 3):requires_grad_()
    local gradient = sm.tensor(directions, { 2, 1, time, time }, options):transpose(3, 4)
    local mask = sm.tensor(mask_values, { context, context }, options)
    sm.memory.scope(function() end)
    local before = sm.memory.stats().requested_bytes
    local actual, allocations = check.allocations(causal_softmax, scores, divisor, mask)
    assert(allocations == 1, "wide causal softmax should allocate only its output tensor")
    local output_bytes = actual:numel() * 4
    local stats_bytes = 2 * actual:numel() / time * 4
    assert(sm.memory.stats().requested_bytes - before == output_bytes + stats_bytes,
        "wide causal softmax should save row statistics without retaining exponentials")
    local subset = mask:slice(1, 1, time):slice(2, 1, time)
    local expected = sm.nn.softmax(op("where", subset, scores / divisor, -math.huge), 4)
    assert((actual - expected):abs():max():get() <= 2e-7)
    assert(actual:get(1, 1, 1, 1) == 1 and actual:get(1, 1, 1, 2) == 0)
    actual:backward(gradient, { retain_graph = true })
    local fused_gradient = scores.grad
    assert(fused_gradient:get(1, 1, 1, 2) == 0)
    actual:backward(gradient, { retain_graph = true })
    assert((scores.grad - fused_gradient * 2):abs():max():get() == 0)
    scores:zero_grad()
    expected:backward(gradient)
    assert((fused_gradient - scores.grad):abs():max():get() <= 3e-7)

    local probability, seed = 0.2, 4294967295
    sm.memory.scope(function() end)
    before = sm.memory.stats().requested_bytes
    local dropped = causal_softmax(scores, divisor, mask, probability, seed)
    assert(sm.memory.stats().requested_bytes - before == output_bytes + stats_bytes,
        "fused dropout should keep only its output and softmax row statistics")
    local dropped_reference = sm.nn.dropout(actual, probability, seed)
    assert((dropped - dropped_reference):abs():max():get() == 0)
    scores:zero_grad()
    dropped:backward(gradient)
    local dropped_gradient = scores.grad
    scores:zero_grad()
    dropped_reference:backward(gradient)
    assert((dropped_gradient - scores.grad):abs():max():get() == 0)
end

local function long_attention_inference()
    local time, depth = 545, 7
    local values, mask_values = {}, {}
    for i = 1, 2 * (time + 2) * 3 * 2 * depth do values[i] = ((i * 17) % 37 - 18) / 19 end
    for row = 1, time do
        for column = 1, time do mask_values[#mask_values + 1] = column <= row and 1 or 0 end
    end
    local options = { device = "cuda" }
    local qkv = sm.tensor(values, { 2, time + 2, 3, 2, depth }, options):slice(2, 2, time + 1)
    local q = qkv:select(3, 1):permute({ 1, 3, 2, 4 })
    local k = qkv:select(3, 2):permute({ 1, 3, 2, 4 })
    local v = qkv:select(3, 3):permute({ 1, 3, 2, 4 })
    local mask = sm.tensor(mask_values, { time, time }, options)
    local divisor = math.sqrt(depth)
    assert(attention_inference.supported(q) and not attention_inference.supported(q:to("cpu")))
    sm.no_grad(function()
        local output = attention_inference.call(q, k, v, divisor)
        local scores = q:matmul(k:transpose(3, 4))
        local reference = op("softmax", op("where", mask, scores / divisor, -math.huge), 4):matmul(v)
        assert((output - reference):abs():max():get() <= 2e-6, "long inference differs from FP32 attention")
        assert(output:get(2, 2, 1, 1) == v:get(2, 2, 1, 1), "first query can only attend to its own value")
    end)
end

local function tiled_training_attention(device)
    local options = { heads = 1, context = 24, seed = 1729, device = device, tiled_attention = true }
    local supported = device == "cuda" and require("snowmoon.ops.composites.tiled_attention").supported()
    local ok, tiled = pcall(sm.nn.Attention, 64, options)
    if not supported then
        assert(not ok and tiled:find("tiled attention requires", 1, true), tostring(tiled))
        return
    end
    assert(ok, tiled)
    options.tiled_attention = false
    local eager = sm.nn.Attention(64, options)
    local values = {}
    for i = 1, 24 * 64 do values[i] = ((i * 13) % 37 - 18) / 19 end
    local x = sm.tensor(values, { 1, 24, 64 }, { device = device }):requires_grad_()
    sm.no_grad(function()
        assert((tiled(x) - eager(x)):abs():max():get() == 0, "tiled opt-in changed inference")
    end)
    local matmul = require("snowmoon.backend.cuda.matmul")
    local function run(layer)
        local result = layer(x, 0.2, 17)
        local loss = (result * result):sum()
        loss:backward()
        local gradient = x.grad
        x:zero_grad()
        return result, gradient
    end
    local actual, actual_grad = matmul.with_fast_bfloat16(run, tiled)
    local expected, expected_grad = matmul.with_fast_bfloat16(run, eager)
    local function close(a, b)
        local error = a - b
        return math.sqrt((error * error):sum():get() / (b * b):sum():get()) < 0.012
    end
    assert(close(actual, expected) and close(actual_grad, expected_grad), "tiled opt-in attention diverged from eager")
    local mask = sm.zeros({ 1, 24 }, { device = device }):set_(1, 1, 1)
    local masked = { padding_mask = mask, dropout = 0.2, seed = 17 }
    assert((tiled(x, masked) - eager(x, masked)):abs():max():get() == 0,
        "tiled opt-in should use the masked reference path")
    print("PASS CUDA tiled attention opt-in with seeded dropout, partial tiles and FP32 inference")
end

local function attention_masks(device)
    local function input(values, shape)
        return sm.tensor(values, shape, { device = device })
    end
    local function close(actual, expected)
        assert((actual - expected):abs():max():get() <= 1e-6, "masked attention differs from the unpadded reference")
    end
    local attention = sm.nn.Attention(2, { heads = 2, context = 4, seed = 1729, device = device })
    sm.no_grad(function() attention.project.bias:set_(0.5, 1):set_(-0.25, 2) end)

    local sequence = input({ 1, -2, 0.5, 3 }, { 1, 2, 2 }):requires_grad_()
    local nan = 0 / 0
    local padded = input({ nan, math.huge, 1, -2, 0.5, 3, 1, -2, 0.5, 3, -math.huge, nan },
        { 2, 3, 2 }):requires_grad_()
    local pad = input({ 9, 1, 0, 0, 9, 0, 0, -1 }, { 2, 4 }):slice(2, 2, 4):requires_grad_()
    local unpadded = attention(sequence)
    local padded_output = attention(padded, { padding_mask = pad })
    close(padded_output:select(1, 1):slice(1, 2, 3), unpadded:select(1, 1))
    close(padded_output:select(1, 2):slice(1, 1, 2), unpadded:select(1, 1))
    check.tensor(padded_output:select(1, 1):select(1, 1), { 2 }, { 0, 0 })
    check.tensor(padded_output:select(1, 2):select(1, 3), { 2 }, { 0, 0 })
    padded_output:sum():backward()
    unpadded:sum():backward()
    close(padded.grad:select(1, 1):slice(1, 2, 3), sequence.grad:select(1, 1))
    close(padded.grad:select(1, 2):slice(1, 1, 2), sequence.grad:select(1, 1))
    check.tensor(padded.grad:select(1, 1):select(1, 1), { 2 }, { 0, 0 })
    check.tensor(padded.grad:select(1, 2):select(1, 3), { 2 }, { 0, 0 })
    assert(pad.grad == nil)

    local packed_input = input({ 1, -2, 0.5, 3, -1, 2, 3, 0 }, { 1, 4, 2 }):requires_grad_()
    local pair = input({ 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0 }, { 4, 4 }):transpose(1, 2)
    local packed_output = attention(packed_input, { attention_mask = pair })
    close(packed_output:slice(2, 1, 2), attention(packed_input:slice(2, 1, 2)))
    close(packed_output:slice(2, 3, 4), attention(packed_input:slice(2, 3, 4)))
    local combined = { padding_mask = input({ 0, 0, 1, 0 }, { 1, 4 }), attention_mask = pair }
    local combined_output = attention(packed_input, combined)
    close(combined_output:slice(2, 4, 4), attention(packed_input:slice(2, 4, 4)))
    check.tensor(combined_output:select(2, 3), { 1, 2 }, { 0, 0 })
    check.gradient(function(x) return attention(x, combined) end, { packed_input:detach() })

    local full_block = sm.ones({ 1, 4, 4 }, { device = device })
    local batched = attention(packed_input:expand({ 2, 4, 2 }), {
        attention_mask = sm.concat({ pair:to(device):reshape({ 1, 4, 4 }), full_block }, 1),
    })
    close(batched:select(1, 1), packed_output:select(1, 1))
    check.tensor(batched:select(1, 2), { 4, 2 }, { 0, 0, 0, 0, 0, 0, 0, 0 })
    for _, parameter in ipairs(attention:parameters()) do parameter:zero_grad() end
    local blocked = attention(packed_input, { attention_mask = full_block })
    assert(blocked:requires_grad())
    check.tensor(blocked, { 1, 4, 2 }, { 0, 0, 0, 0, 0, 0, 0, 0 })
    blocked:sum():backward()
    check.tensor(packed_input.grad, { 1, 4, 2 }, { 0, 0, 0, 0, 0, 0, 0, 0 })
    for _, parameter in ipairs(attention:parameters()) do
        assert(parameter.grad:abs():max():get() == 0, "fully blocked attention must have zero parameter gradients")
    end
    local empty = attention(packed_input, { attention_mask = full_block, dropout = function(weights)
        assert(weights:abs():max():get() == 0)
        return weights + 1
    end })
    check.tensor(empty, { 1, 4, 2 }, { 0, 0, 0, 0, 0, 0, 0, 0 })

    local previous = attention(packed_input, 0.2, 17)
    close(attention(packed_input, { dropout = 0.2, seed = 17 }), previous)
    local callable = setmetatable({}, {__call = function(_, weights) return weights end})
    close(attention(packed_input, callable), attention(packed_input))
    check.fails("Attention padding_mask", function() attention(packed_input, { padding_mask = pair }) end)
    check.fails("Attention attention_mask", function() attention(packed_input, { attention_mask = pad }) end)
    check.fails("unknown Attention forward option", function() attention(packed_input, { mask = pair }) end)
    print("PASS " .. device .. " attention padding, pairwise blocks, dropout, and masked gradients")
end

local function cached_masks(device)
    do
        local function input(values, shape)
            return sm.tensor(values, shape, { device = device })
        end
        local function compare(actual, expected, message)
            local tolerance = device == "cuda" and 1e-4 or 1e-5
            assert((actual - expected):abs():max():get() <= tolerance, message)
        end
        local attention = sm.nn.Attention(4, { heads = 2, context = 6, seed = 1731, device = device })
        sm.no_grad(function()
            for index = 1, 12 do attention.qkv.bias:set_(0.07 * index, index) end
            for index = 1, 4 do attention.project.bias:set_(0.31 * index - 0.4, index) end
        end)
        local function deterministic_values(batch, time, width, offset)
            local values = {}
            for index = 1, batch * time * width do
                values[index] = (((index + offset) * 13) % 29 - 14) / 7
            end
            return values
        end
        local values = deterministic_values(2, 6, 4, 0)
        -- Put extreme values in padded positions to prove they are never read.
        values[21], values[22], values[23], values[24] = 0 / 0, math.huge, -math.huge, 0 / 0
        values[37], values[41], values[45] = math.huge, 0 / 0, -math.huge
        local full_input = input(values, { 2, 6, 4 })
        local full_mask = input({ 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1 }, { 2, 6 })
        local full = attention(full_input, { padding_mask = full_mask })
        compare(full:slice(1, 1, 1):slice(2, 1, 5),
            attention(full_input:slice(1, 1, 1):slice(2, 1, 5)), "masked padding leaked into valid attention prefix")
        compare(full:slice(1, 2, 2):slice(2, 1, 3),
            attention(full_input:slice(1, 2, 2):slice(2, 1, 3)), "masked row 2 padding leaked into valid prefix")
        assert(full:isfinite():all():get(), "padded extreme values leaked into masked attention")

        local function cached_chunks(mask, pairwise)
            local cache = sm.nn.KVCache({ batch = 2, heads = 2, capacity = 6,
                key_depth = 2, value_depth = 2, device = device })
            local chunks, starts = {}, { 1, 3, 4 }
            local ends = { 2, 3, 6 }
            for index = 1, 3 do
                local first, last = starts[index], ends[index]
                local options = { cache = cache, padding_mask = mask:slice(2, 1, last) }
                if pairwise then
                    options.attention_mask = pairwise:slice(1, first, last):slice(2, 1, last)
                end
                chunks[index] = sm.no_grad(function()
                    return attention(full_input:slice(2, first, last), options)
                end)
            end
            assert(cache:length() == 6, "masked cached attention length mismatch")
            return sm.concat(chunks, 2), cache
        end
        local cached = cached_chunks(full_mask)
        compare(cached, full, "cached padded attention differs from uncached attention")

        local pair_values = {}
        for row = 1, 6 do
            for column = 1, 6 do
                local allowed = column <= row and not (row == 4) and (row ~= 5 or column == 1 or column == 5)
                pair_values[#pair_values + 1] = allowed and 0 or 1
            end
        end
        local pair = input(pair_values, { 6, 6 })
        local full_pair = attention(full_input, { padding_mask = full_mask, attention_mask = pair })
        check.tensor(full_pair:select(1, 1):select(1, 4), { 4 }, { 0, 0, 0, 0 })
        compare(full_pair:select(1, 2):select(1, 1), full:select(1, 2):select(1, 1),
            "pairwise attention mask changed an allowed row")
        local cached_pair, cache = cached_chunks(full_mask, pair)
        compare(cached_pair, full_pair, "cached pairwise masked attention differs from uncached")
        check.tensor(cached_pair:select(1, 1):select(1, 4), { 4 }, { 0, 0, 0, 0 })

        -- Shared [time, total] attention masks and single-token cached decode.
        cache:reset()
        local prefill = sm.no_grad(function()
            return attention(full_input:slice(2, 1, 2), {
                cache = cache, padding_mask = full_mask:slice(2, 1, 2),
                attention_mask = pair:slice(1, 1, 2):slice(2, 1, 2),
            })
        end)
        compare(prefill, full_pair:slice(2, 1, 2), "cached prefill with shared pairwise mask mismatch")
        for position = 3, 5 do
            local decoded = sm.no_grad(function()
                return attention(full_input:slice(2, position, position), {
                    cache = cache, padding_mask = full_mask:slice(2, 1, position),
                    attention_mask = pair:slice(1, position, position):slice(2, 1, position),
                })
            end)
            compare(decoded, full_pair:slice(2, position, position),
                "single-token masked decode mismatch at position " .. position)
        end

        check.fails("cached padding_mask expects [batch, total_length]", function()
            sm.no_grad(function()
                attention(full_input:slice(2, 2, 3), {
                    cache = sm.nn.KVCache({ batch = 2, heads = 2, capacity = 6,
                        key_depth = 2, value_depth = 2, device = device }),
                    padding_mask = full_mask:slice(2, 1, 1),
                })
            end)
        end)
        local decode_cache = sm.nn.KVCache({ batch = 2, heads = 2, capacity = 6,
            key_depth = 2, value_depth = 2, device = device })
        sm.no_grad(function()
            attention(full_input:slice(2, 1, 2), { cache = decode_cache,
                padding_mask = full_mask:slice(2, 1, 2) })
        end)
        check.fails("cached attention_mask expects [time, total_length]", function()
            sm.no_grad(function()
                attention(full_input:slice(2, 3, 3), { cache = decode_cache,
                    padding_mask = full_mask:slice(2, 1, 3), attention_mask = pair })
            end)
        end)
        check.fails("cached Attention requires zero dropout", function()
            sm.no_grad(function()
                attention(full_input:slice(2, 3, 3), { cache = decode_cache,
                    padding_mask = full_mask:slice(2, 1, 3), dropout = 0.2 })
            end)
        end)
    end
end

return function(device)
    check.fails("Attention causal must be a boolean", function()
        sm.nn.Attention(4, { heads = 2, context = 3, device = device, causal = "no" })
    end)
    check.fails("Attention bias must be a boolean", function()
        sm.nn.Attention(4, { heads = 2, context = 3, device = device, bias = "false" })
    end)
    check.fails("Attention tiled_attention must be a boolean", function()
        sm.nn.Attention(4, { heads = 2, context = 3, device = device, tiled_attention = 0 })
    end)
    local attention = sm.nn.Attention(4, { heads = 2, context = 3, seed = 1729, device = device })
    local function input(values, shape)
        return sm.tensor(values, shape, { device = device })
    end
    local first = input({ 1, 2, 3, 4, -1, 1, 0, 0.5, 2, 2, 1, -1 }, { 1, 3, 4 })
    local second = input({ 1, 2, 3, 4, -1, 1, 0, 0.5, -9, 8, 7, 6 }, { 1, 3, 4 })
    sm.no_grad(function()
        local before = attention(first):to("cpu")
        local after = attention(second):to("cpu")
        local short = attention(first:slice(2, 1, 2)):to("cpu")
        local seeded = attention(first, 0.2, 17)
        local callback = attention(first, function(weights) return sm.nn.dropout(weights, 0.2, 17) end)
        assert((seeded - callback):abs():max():get() == 0)
        for time = 1, 2 do
            for feature = 1, 4 do
                local value = before:get(1, time, feature)
                assert(math.abs(value - after:get(1, time, feature)) < 1e-6, "attention read a future token")
                assert(math.abs(value - short:get(1, time, feature)) < 1e-6, "attention prefix changed with length")
            end
        end
        assert(math.abs(before:get(1, 3, 1) - after:get(1, 3, 1)) > 0.01)
    end)
    check.gradient(function(x) return attention(x) end,
        { input({ 0.5, -0.3, 0.2, 0.1, -0.2, 0.7, 0.3, 0.4 }, { 1, 2, 4 }) })
    do
        local bf_attention = sm.nn.Attention(4, { heads = 2, context = 3, seed = 1729, device = device })
        local raw = input({ 1, 2, 3, 4, -1, 1, 0, 0.5, 2, 2, 1, -1 }, { 1, 3, 4 }):cast("bfloat16")
        local bf_input = raw:requires_grad_()
        local bf_output = bf_attention(bf_input)
        assert(bf_output:dtype() == "bfloat16")
        local ref_attention = sm.nn.Attention(4, { heads = 2, context = 3, seed = 1729, device = device })
        local ref_input = raw:detach():cast("float32"):requires_grad_()
        local ref_output = ref_attention(ref_input):cast("bfloat16")
        assert((bf_output:cast("float32") - ref_output:cast("float32")):abs():max():get() == 0)
        local probe = sm.ones(bf_output:shape(), { device = device })
        local bf_loss = (bf_output:cast("float32") * probe):sum()
        bf_loss:backward()
        assert(bf_input.grad and bf_input.grad:dtype() == "float32" and bf_input.grad:isfinite():all():get())
        for _, parameter in ipairs(bf_attention:parameters()) do
            assert(parameter.grad and parameter.grad:dtype() == "float32"
                and parameter.grad:isfinite():all():get())
        end
    end
    attention_masks(device)
    cached_masks(device)
    if device == "cuda" then
        for _, time in ipairs({ 2, 13, 64, 128, 129, 257, 512, 1024 }) do wide_causal_softmax(time) end
        print("PASS CUDA causal softmax at widths 2, 13, 64, 128, 129, 257, 512 and 1024 with mask, dropout, offsets and strided gradients")
        long_attention_inference()
        print("PASS CUDA long FP32 causal inference with offset, non-contiguous QKV")
    end
    tiled_training_attention(device)
end
