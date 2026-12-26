-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Long-context attention-scope visibility benchmark: full causal vs sliding
-- window vs sliding window + retained sink tokens. The current KVCache keeps
-- full-prefix storage; scope options restrict visibility at read time, so the
-- cache-byte report is intentionally identical across modes.
-- Usage: luajit benchmarks/stage4/attention_scope.lua [cpu|cuda]

local sm = require("snowmoon")
local now = require("benchmarks.clock")
local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")

local batch, heads, kv_heads, depth, value_depth = 1, 4, 2, 8, 8
local contexts = { 128, 256, 512 }
local window, sinks = 64, 4
local samples = 5

local function synchronize()
    if device == "cuda" then sm.cuda.synchronize() end
end

local function median(values)
    local copy = {}
    for index, value in ipairs(values) do copy[index] = value end
    table.sort(copy)
    return copy[math.floor((#copy + 1) / 2)]
end

local function visible_average(time, window_size, sink_tokens)
    local total = 0
    for query = 1, time do
        local earliest = query - window_size + 1
        local count = 0
        for key = 1, time do
            if key <= query and (key >= earliest or (sink_tokens > 0 and key <= sink_tokens)) then
                count = count + 1
            end
        end
        total = total + count
    end
    return total / time
end

local function measure(query, key, value, options)
    local output
    for _ = 1, 2 do
        sm.no_grad(function() output = sm.nn.scaled_dot_product_attention(query, key, value, options) end)
    end
    synchronize()
    local timings = {}
    for index = 1, samples do
        synchronize()
        local start = now()
        sm.no_grad(function()
            output = sm.nn.scaled_dot_product_attention(query, key, value, options)
        end)
        synchronize()
        timings[index] = now() - start
    end
    assert(output:isfinite():all():get(), "attention scope output is not finite")
    return median(timings)
end

local results = {}
for _, context in ipairs(contexts) do
    local generator_q = sm.random.generator(101 + context)
    local generator_k = sm.random.generator(102 + context)
    local generator_v = sm.random.generator(103 + context)
    local query = sm.randn({ batch, heads, context, depth }, generator_q, { device = device })
    local key = sm.randn({ batch, kv_heads, context, depth }, generator_k, { device = device })
    local value = sm.randn({ batch, kv_heads, context, value_depth }, generator_v, { device = device })

    local full = { causal = true }
    local slid = { causal = true, window_size = window }
    local sink = { causal = true, window_size = window, sink_tokens = sinks }
    local full_ms = measure(query, key, value, full)
    local slid_ms = measure(query, key, value, slid)
    local sink_ms = measure(query, key, value, sink)
    -- Sanity check: a window covering all positions with no sinks is full causal.
    local sanity = sm.no_grad(function()
        return sm.nn.scaled_dot_product_attention(query, key, value,
            { causal = true, window_size = context })
    end)
    local reference = sm.no_grad(function()
        return sm.nn.scaled_dot_product_attention(query, key, value, full)
    end)
    local sanity_error = (sanity - reference):abs():max():get()
    assert(sanity_error <= (device == "cuda" and 1e-4 or 1e-5), "full-window sanity mismatch: " .. sanity_error)

    local scoped_reference = sm.no_grad(function()
        return sm.nn.scaled_dot_product_attention(query, key, value, sink)
    end)
    local compact = sm.nn.KVCache({ batch = batch, heads = kv_heads, key_depth = depth,
        value_depth = value_depth, capacity = context, window_size = window, sink_tokens = sinks, device = device })
    local compact_output = sm.no_grad(function()
        return sm.nn.scaled_dot_product_attention(query, key, value, {
            causal = true, cache = compact, window_size = window, sink_tokens = sinks,
        })
    end)
    assert(compact:length() == context)
    local compact_error = (compact_output - scoped_reference):abs():max():get()
    local tolerance = device == "cuda" and 2e-4 or 2e-5
    assert(compact_error <= tolerance, "compact cache parity mismatch: " .. compact_error)
    assert(compact:retained_length() <= compact:retained_capacity())

    local score_bytes = batch * heads * context * context * 4
    local cache_bytes = 2 * batch * kv_heads * context * depth * 4
    local compact_bytes = 2 * batch * kv_heads * compact:retained_capacity() * depth * 4
    results[#results + 1] = {
        context = context, full_ms = full_ms, slid_ms = slid_ms, sink_ms = sink_ms,
        score_bytes = score_bytes, cache_bytes = cache_bytes, compact_bytes = compact_bytes,
        compact_retained = compact:retained_length(), compact_capacity = compact:retained_capacity(),
        compact_error = compact_error,
        full_visible = visible_average(context, context, 0),
        slid_visible = visible_average(context, window, 0),
        sink_visible = visible_average(context, window, sinks),
    }
end

for _, r in ipairs(results) do
    print(("STAGE4 attention_scope context=%d full_ms=%.4f window_ms=%.4f window_sink_ms=%.4f full_avg_keys=%.2f window_avg_keys=%.2f window_sink_avg_keys=%.2f dense_score_bytes=%d dense_cache_bytes=%d compact_cache_bytes=%d compact_retained=%d compact_capacity=%d compact_max_error=%.9g")
        :format(r.context, r.full_ms, r.slid_ms, r.sink_ms, r.full_visible, r.slid_visible,
            r.sink_visible, r.score_bytes, r.cache_bytes, r.compact_bytes,
            r.compact_retained, r.compact_capacity, r.compact_error))
end
local max_compact_error = 0
for _, r in ipairs(results) do max_compact_error = math.max(max_compact_error, r.compact_error) end
print(("STAGE4 attention_scope_result passed=true device=%s window=64 sink_tokens=4 cache_semantics=dense_prefix_and_compact_retention compact_max_error=%.9g tolerance=%g")
    :format(device, max_compact_error, device == "cuda" and 2e-4 or 2e-5))
