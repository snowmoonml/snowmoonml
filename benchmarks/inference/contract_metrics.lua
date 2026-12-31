-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")

-- Both planning and replay use the definitions for the same measurements.
local function describe(samples, duration, sample_ms)
    local function metric(unit, scope, aggregation, population)
        population = population or "requests"
        return setmetatable({ unit = unit, scope = scope, aggregation = aggregation,
            population = population, samples = population == "requests" and samples or nil }, json.object)
    end
    local result = setmetatable({
        request_latency = metric("ms", "in_process_request", "median"),
        first_token_latency = metric("ms", "in_process_request", "median"),
        decode_latency = metric("ms/token", "after_first_token", "median"),
        decode_throughput = metric("token/s", "after_first_token", "reciprocal_of_median_latency"),
        reserved_memory_peak = metric("By", "runtime_allocator", "max"),
    }, json.object)
    if (duration or 0) > 0 then
        result.measured_request_time = metric("ms", "in_process_request", "sum")
    end
    if (sample_ms or 0) > 0 then
        result.device_memory_peak = metric("By", "sampled_device_memory", "max", "polls")
        result.device_memory_growth = metric("By", "sampled_device_memory_above_prelaunch_baseline", "max", "polls")
    end
    return result
end

local function summarize(trials, context, generated, duration, sample_ms)
    assert(#trials > 0, "missing raw trials")
    local function measure(value, name, zero_allowed)
        assert(type(value) == "number" and value < math.huge and (value > 0 or (zero_allowed and value == 0)),
            "invalid trial " .. name)
        return value
    end

    local total, first, decode, peak, measured = {}, {}, {}, 0, 0
    for i, trial in ipairs(trials) do
        assert(trial.trial == i and trial.context == context and trial.generated == generated,
            "mismatched workload or out-of-order trial")
        total[i] = measure(trial.total_ms, "total_ms")
        measured = measured + total[i]
        first[i] = measure(trial.ttft_ms, "ttft_ms")
        decode[i] = measure(trial.decode_ms, "decode_ms") / (generated - 1)
        assert(trial.ttft_ms <= trial.total_ms and trial.decode_ms <= trial.total_ms, "invalid timing boundary")
        peak = math.max(peak, measure(trial.peak_reserved_bytes, "peak_reserved_bytes", true))
    end
    local function median(values)
        table.sort(values)
        return (values[math.floor((#values + 1) / 2)] + values[math.ceil((#values + 1) / 2)]) / 2
    end

    local metrics = describe(#trials, duration, sample_ms)
    metrics.request_latency.value = median(total)
    metrics.first_token_latency.value = median(first)
    metrics.decode_latency.value = median(decode)
    metrics.decode_throughput.value = 1000 / metrics.decode_latency.value
    metrics.reserved_memory_peak.value = peak
    if metrics.measured_request_time then metrics.measured_request_time.value = measured end
    return metrics
end

local function read_gpu(metrics, path)
    local file = assert(io.open(path, "r"))
    local baseline, peak, samples, invalid = nil, 0, 0, nil
    local header = file:read("*l")
    for line in file:lines() do
        local bytes = tonumber(line:match("^[^,]+,%s*(%d+)%s+MiB%s*,"))
        if not bytes then invalid = line; break end
        samples = samples + 1
        baseline = baseline or bytes
        peak = math.max(peak, bytes)
    end
    assert(file:close())
    assert(header and header:match("^timestamp,%s*memory%.used") and not invalid and samples >= 2,
        "incomplete or invalid GPU memory samples: " .. path)
    metrics.device_memory_peak.value, metrics.device_memory_peak.samples = peak * 1024 ^ 2, samples
    metrics.device_memory_growth.value, metrics.device_memory_growth.samples = (peak - baseline) * 1024 ^ 2, samples
end

return { version = "snowmoon.inference.request.v1", describe = describe, summarize = summarize, read_gpu = read_gpu }
