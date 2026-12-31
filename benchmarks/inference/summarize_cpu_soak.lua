-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local path, ttft_limit, tpot_limit, request_limit = unpack(arg)
assert(#arg == 1 or #arg == 4, "usage: summarize_cpu_soak.lua LOG [TTFT_MS TPOT_MS REQUEST_MS]")
local function limit(value)
    value = tonumber(value)
    assert(value and value > 0 and value < math.huge, "latency limits must be positive milliseconds")
    return value
end
if #arg == 4 then
    ttft_limit, tpot_limit, request_limit = limit(ttft_limit), limit(tpot_limit), limit(request_limit)
end

local ttft, tpot, itl, request = {}, {}, {}, {}
local good, output, input, wall, cache_mode = 0, 0, 0, 0, nil
local file = assert(io.open(path))
for line in file:lines() do
    local row = json.decode(line)
    if row.stage == "load" then cache_mode = row.cache_mode end
    if row.trial ~= nil then
        local intervals = assert(row.token_intervals_ms, "missing token intervals")
        assert(row.trial == #request + 1 and row.elapsed_ms > wall
            and row.generated >= 2 and #intervals == row.generated - 1, "inconsistent request trace")
        local first, decode = row.ttft_ms, row.decode_ms
        local duration, per_token = first + decode, decode / (row.generated - 1)
        ttft[#ttft + 1], tpot[#tpot + 1], request[#request + 1] = first, per_token, duration
        for _, elapsed in ipairs(intervals) do itl[#itl + 1] = elapsed end
        input, output = input + row.context, output + row.generated
        wall = row.elapsed_ms
        if ttft_limit and first <= ttft_limit and per_token <= tpot_limit and duration <= request_limit then
            good = good + 1
        end
    end
end
file:close()
assert(#request > 0, "expected completed requests")

local function describe(values)
    table.sort(values)
    local function percentile(p)
        local position = 1 + (#values - 1) * p / 100
        local low = math.floor(position)
        return values[low] + (values[math.ceil(position)] - values[low]) * (position - low)
    end
    return { count = #values, median = percentile(50), p90 = percentile(90), p95 = percentile(95),
        p99 = percentile(99), max = values[#values] }
end

local seconds = wall / 1000
local report = {
    scope = "local CPU generation", cache_mode = cache_mode, elapsed_s = seconds,
    completed_requests = #request, input_tokens = input, output_tokens = output,
    requests_per_second = #request / seconds, output_tokens_per_second = output / seconds,
    total_tokens_per_second = (input + output) / seconds,
    ttft_ms = describe(ttft), tpot_ms = describe(tpot), token_gap_ms = describe(itl), request_ms = describe(request),
}
if ttft_limit then
    report.goodput = { requests = good, requests_per_second = good / seconds,
        ttft_limit_ms = ttft_limit, tpot_limit_ms = tpot_limit, request_limit_ms = request_limit }
end
print(json.encode(report))
