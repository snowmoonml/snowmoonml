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
    print("PASS CUDA tiled attention opt-in with seeded dropout, partial tiles and FP32 inference")
end

return function(device)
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
    if device == "cuda" then
        for _, time in ipairs({ 129, 257, 512, 1024 }) do wide_causal_softmax(time) end
        print("PASS CUDA causal softmax at widths 129, 257, 512 and 1024 with mask, dropout, offsets and strided gradients")
        long_attention_inference()
        print("PASS CUDA long FP32 causal inference with offset, non-contiguous QKV")
    end
    tiled_training_attention(device)
end
