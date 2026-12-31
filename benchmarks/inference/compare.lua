-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local contract = require("benchmarks.contract")
local adapter = require("benchmarks.inference.contract_adapter")

local measures = {
    { "request_latency", 1 }, { "first_token_latency", 1 }, { "decode_latency", 1 }, { "decode_throughput", -1 },
    { "reserved_memory_peak", 1 }, { "device_memory_peak", 1 }, { "device_memory_growth", 1 },
}

local tuning_fields = { direct_bf16_gemm = true, fast_gate = true, snowmoon_prefill_chunk = true,
    snowmoon_kv_preallocate = true, snowmoon_cold_cache = true }
local matching_fields = { "schema_version", "measurement_version", "case", "variant", "model", "checkpoint_revision", "image", "contexts",
    "generated", "trials", "libtorch", "duration_seconds", "gpu_sample_ms", "trace_tokens" }
local host_fields = { gpu_uuid = "string", gpu_name = "string", capability = "string", memory_bytes = "number",
    driver = "string", torch = "string", cuda = "string", cpu_threads = "number" }

local function matching_plan(before, after, vary)
    for _, field in ipairs(matching_fields) do
        assert(json.encode(before[field] or json.null) == json.encode(after[field] or json.null),
            "run plans differ in " .. field)
    end
    for field in pairs(tuning_fields) do
        if field ~= vary then assert(before[field] == after[field], "run plans differ in " .. field) end
    end
    if vary then
        assert(tuning_fields[vary], "--vary must name one Snowmoon tuning field")
        assert(before[vary] ~= after[vary], "both plans have the same " .. vary)
        return { field = vary, baseline = before[vary], candidate = after[vary] }
    end
end

local function host(directory)
    local file = io.open(directory .. "/environment.json", "r")
    if not file then return end
    local raw = assert(file:read("*a"))
    assert(file:close())
    local value = json.decode(raw)
    assert(value.schema == "snowmoon.benchmark.cuda_environment.v1", "unsupported CUDA environment schema")
    return value
end

local function match_host(before, after)
    if not before or not after then return "unverified" end
    local unknown, different = false, false
    local function valid(value, kind)
        if kind == "string" then return type(value) == "string" and value:match("%S") end
        return type(value) == "number" and value > 0 and value < math.huge and value % 1 == 0
    end
    for field, kind in pairs(host_fields) do
        local a, b = before[field], after[field]
        if not valid(a, kind) or not valid(b, kind) then
            unknown = true
        elseif a ~= b then
            different = true
        end
    end
    if different then return "different" end
    if unknown then return "unverified" end
    return "matched"
end

local function run_report(path, plan, gate)
    local file, err, code = io.open(path .. "/policy.json", "r")
    local policy_source, policy = "saved", nil
    if not file then
        assert(code == 2 and not gate, err)
        policy_source, policy = "standard_default", adapter.standard_policy(plan)
    else
        policy = json.decode(assert(file:read("*a")))
        assert(file:close())
    end
    local report, status = adapter.evaluate("grade", path, plan, policy)
    if status == 2 then
        for _, cell in ipairs(report.cells) do
            if cell.error then error("Invalid evidence in " .. path .. ": " .. cell.error, 0) end
        end
        error("Could not read run evidence in " .. path, 0)
    end
    return report, policy_source
end

return function(before_dir, after_dir, options)
    local limit, metric = options.limit, options.metric
    local found = false
    for _, measure in ipairs(measures) do if measure[1] == metric then found = true end end
    assert(not metric or found, "unknown comparison metric " .. tostring(metric))
    assert(not limit or (metric and limit >= 0 and limit < math.huge), "a finite nonnegative regression limit requires --metric")
    if limit then
        local absolute = require("snowmoon.core.checkpoint_file").absolute
        assert(absolute(before_dir) ~= absolute(after_dir), "a regression limit requires two distinct run directories")
    end

    local before_plan = contract.read_json(before_dir .. "/plan.json")
    local after_plan = contract.read_json(after_dir .. "/plan.json")
    local varied = matching_plan(before_plan, after_plan, options.vary)
    local before_host, after_host = host(before_dir), host(after_dir)
    local host_match = match_host(before_host, after_host)
    assert(not limit or host_match == "matched", "regression limits require matching captured CUDA environments")
    assert(not limit or before_plan.measurement_version, "regression limits require a recorded measurement version")
    local before, baseline_policy = run_report(before_dir, before_plan, limit)
    local after, candidate_policy = run_report(after_dir, after_plan, limit)
    assert(before.measurement_version == after.measurement_version, "run measurement versions differ")
    assert(#before.cells == #after.cells and #before.cells > 0, "run cell counts differ")
    local rows = setmetatable({}, json.array)
    local failed = limit ~= nil and (not before.ok or not after.ok)
    for index, a in ipairs(before.cells) do
        local b = after.cells[index]
        assert(a.runtime == b.runtime and a.prompt_tokens == b.prompt_tokens, "run cells are not aligned")
        for _, measure in ipairs(measures) do
            local name, direction = unpack(measure)
            local x, y = a.result.metrics[name], b.result.metrics[name]
            if (not metric and (x or y)) or metric == name then
                assert(x and y, "missing " .. name .. " for " .. a.runtime)
                for _, field in ipairs({ "unit", "scope", "aggregation", "population" }) do
                    assert(x[field] == y[field], "incompatible " .. field .. " for " .. name)
                end
                local delta = y.value - x.value
                local regression = x.value > 0 and 100 * direction * (delta / x.value) or nil
                if regression and math.abs(regression) == math.huge then regression = nil end
                assert(not limit or regression, "cannot gate " .. name .. " without a finite percentage change")
                if limit and regression > limit + 1e-10 then failed = true end
                rows[#rows + 1] = { runtime = a.runtime, prompt_tokens = a.prompt_tokens, metric = name, unit = x.unit,
                    baseline = x.value, candidate = y.value, baseline_samples = x.samples, candidate_samples = y.samples,
                    delta = delta, regression_pct = regression }
            end
        end
    end
    return { schema = "snowmoon.benchmark.comparison.v1", case = before.case, measurement_version = before.measurement_version,
        baseline = before_dir, candidate = after_dir, host_match = host_match, varied = varied, limit_pct = limit,
        baseline_policy = baseline_policy, candidate_policy = candidate_policy,
        baseline_policy_ok = before.ok, candidate_policy_ok = after.ok, ok = not failed, rows = rows }, failed and 1 or 0
end
