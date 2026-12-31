-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local path, context, generated, duration, trials = unpack(arg)
context, generated, duration = tonumber(context), tonumber(generated), tonumber(duration)
trials = trials and tonumber(trials) or 3
assert(path and context and generated and duration and trials >= 1, "expected LOG CONTEXT GENERATED DURATION_MS [TRIALS]")

local ttft, decode, total = {}, {}, {}
local peaks = { prefill = {}, decode = {} }
local load, first_reserved, last_reserved, measured_ms = nil, nil, nil, 0
local first_request, last_request
local file = assert(io.open(path))
for line in file:lines() do
    local row = json.decode(line)
    if row.stage == "load" then
        load = row
    elseif row.trial then
        assert(row.trial == #total + 1 and row.context == context and row.generated == generated,
            "unexpected trial, context, or output length")
        local prefill, generation = assert(row.prefill_pool, "missing prefill stats"),
            assert(row.decode_pool, "missing decode stats")
        first_reserved = first_reserved or generation.reserved_bytes
        last_reserved = generation.reserved_bytes
        for _, field in ipairs({ "peak_allocated_bytes", "peak_reserved_bytes" }) do
            peaks.prefill[field] = math.max(peaks.prefill[field] or 0, prefill[field])
            peaks.decode[field] = math.max(peaks.decode[field] or 0, generation[field])
        end
        total[#total + 1] = row.total_ms
        ttft[#ttft + 1] = row.ttft_ms
        decode[#decode + 1] = row.decode_ms / (generated - 1)
        measured_ms = measured_ms + row.total_ms
        first_request, last_request = first_request or row, row
    end
end
file:close()
assert(load and #total >= trials and measured_ms >= duration, "incomplete sustained run")

local function describe(samples)
    table.sort(samples)
    local n = #samples
    return { min = samples[1], median = (samples[math.floor((n + 1) / 2)] + samples[math.ceil((n + 1) / 2)]) / 2,
        max = samples[n] }
end

local function steady(samples)
    local later = {}
    for i = 2, #samples do later[#later + 1] = samples[i] end
    if #later == 0 then return end
    return describe(later)
end

print(json.encode({
    runtime = load.runtime, cache = first_request.cache, context = context, generated = generated, requests = #total,
    first_request_ttft_ms = ttft[1],
    steady_ttft_ms = steady(ttft), steady_decode_ms_per_token = steady(decode),
    first_request_start_pool = first_request.start_pool, last_request_start_pool = last_request.start_pool,
    measured_ms = measured_ms, ttft_ms = describe(ttft), decode_ms_per_token = describe(decode),
    total_ms = describe(total), load = load, phase_peaks = peaks,
    first_decode_end_reserved_bytes = first_reserved, last_decode_end_reserved_bytes = last_reserved,
}))
