-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local metric_fields = { "unit", "scope", "aggregation", "population" }

local function read_json(path)
    local file = assert(io.open(path, "r"))
    local source = assert(file:read("*a"))
    assert(file:close())
    return json.decode(source)
end

local function object(value, path, keys)
    assert(getmetatable(value) == json.object, path .. " must be an object")
    if keys then
        for key in pairs(value) do
            assert(keys[key], path .. ": unknown field " .. key)
        end
    end
end

local function label(value, path)
    assert(type(value) == "string" and value:match("%S"), path .. " must be a nonempty string")
end

local function finite(value)
    return type(value) == "number" and value > -math.huge and value < math.huge
end

local function count(value, path)
    assert(finite(value) and value >= 1 and value < 2 ^ 53 and value % 1 == 0,
        path .. " must be a positive integer")
end

local function validate_policy(policy)
    object(policy, "policy", { schema = true, case = true, inputs = true, metrics = true })
    assert(policy.schema == "snowmoon.benchmark.policy.v1", "unsupported benchmark policy schema")
    label(policy.case, "policy.case")
    object(policy.inputs, "policy.inputs")
    for key, value in pairs(policy.inputs) do
        assert(finite(value) or type(value) == "boolean" or type(value) == "string",
            "policy.inputs." .. key .. " must be a finite number, boolean, or string")
    end
    object(policy.metrics, "policy.metrics")
    assert(next(policy.metrics), "policy.metrics must declare at least one metric")
    for name, rule in pairs(policy.metrics) do
        local path = "policy.metrics." .. name
        label(name, "metric name")
        object(rule, path, { unit = true, scope = true, aggregation = true, population = true, min_samples = true,
            min = true, max = true, optional = true })
        for _, field in ipairs(metric_fields) do label(rule[field], path .. "." .. field) end
        count(rule.min_samples, path .. ".min_samples")
        assert(rule.optional == nil or type(rule.optional) == "boolean", path .. ".optional must be a boolean")
        assert(rule.min == nil or finite(rule.min), path .. ".min must be finite")
        assert(rule.max == nil or finite(rule.max), path .. ".max must be finite")
        assert(not (rule.min and rule.max) or rule.min <= rule.max, path .. ": min exceeds max")
        assert(not rule.optional or (rule.min == nil and rule.max == nil), path .. ": thresholds require a metric")
    end
end

local function check_inputs(policy, record, kind)
    assert(record.case == policy.case, kind .. " case does not match policy")
    label(record.runtime, kind .. ".runtime")
    object(record.inputs, kind .. ".inputs")
    for key, expected in pairs(policy.inputs) do
        assert(record.inputs[key] == expected, kind .. ".inputs." .. key .. " does not match policy")
    end
    for key in pairs(record.inputs) do
        assert(policy.inputs[key] ~= nil, kind .. ".inputs: undeclared field " .. key)
    end
end

local function validate_metrics(metrics, kind, observed)
    local prefix = kind .. ".metrics"
    object(metrics, prefix)
    local fields = { unit = true, scope = true, aggregation = true, population = true, samples = true }
    if observed then fields.value = true end
    for name, metric in pairs(metrics) do
        local path = prefix .. "." .. name
        label(name, "metric name")
        object(metric, path, fields)
        for _, field in ipairs(metric_fields) do label(metric[field], path .. "." .. field) end
        if observed or metric.samples ~= nil then count(metric.samples, path .. ".samples") end
        if observed then assert(finite(metric.value), path .. ".value must be finite") end
    end
end

local function preflight(policy, plan)
    object(plan, "plan", { schema = true, case = true, inputs = true, runtime = true, metrics = true })
    assert(plan.schema == "snowmoon.benchmark.plan.v1", "unsupported benchmark plan schema")
    check_inputs(policy, plan, "plan")
    validate_metrics(plan.metrics, "plan", false)
    local failures = setmetatable({}, json.array)
    local unavailable = setmetatable({}, json.array)
    for name, rule in pairs(policy.metrics) do
        local metric = plan.metrics[name]
        local reason
        if metric == nil then
            reason = "no configured collector or adapter provides this metric"
        else
            for _, field in ipairs(metric_fields) do
                if metric[field] ~= rule[field] then
                    reason = field .. " is " .. metric[field] .. ", expected " .. rule[field]
                    break
                end
            end
            if not reason and metric.samples and metric.samples < rule.min_samples then
                reason = ("planned %d samples, expected at least %d"):format(metric.samples, rule.min_samples)
            end
        end
        if reason then
            local diagnostics = rule.optional and unavailable or failures
            diagnostics[#diagnostics + 1] = name .. ": " .. reason
        end
    end
    table.sort(failures)
    table.sort(unavailable)
    return failures, unavailable
end

local function check(policy, result)
    object(result, "result", { schema = true, case = true, inputs = true, runtime = true, source = true, metrics = true })
    assert(result.schema == "snowmoon.benchmark.result.v1", "unsupported benchmark result schema")
    check_inputs(policy, result, "result")
    label(result.source, "result.source")
    validate_metrics(result.metrics, "result", true)

    local failures = setmetatable({}, json.array)
    local unavailable = setmetatable({}, json.array)
    for name, rule in pairs(policy.metrics) do
        local metric = result.metrics[name]
        if metric == nil then
            if rule.optional then
                unavailable[#unavailable + 1] = name
            else
                failures[#failures + 1] = name .. ": required metric missing"
            end
        else
            local path = "result.metrics." .. name
            for _, field in ipairs(metric_fields) do
                assert(metric[field] == rule[field], path .. "." .. field .. " must be " .. rule[field])
            end
            if metric.samples < rule.min_samples then
                failures[#failures + 1] = ("%s: %d samples, expected at least %d"):format(name, metric.samples, rule.min_samples)
            end
            if rule.min and metric.value < rule.min then
                failures[#failures + 1] = ("%s: %.6g %s below %.6g"):format(name, metric.value, rule.unit, rule.min)
            end
            if rule.max and metric.value > rule.max then
                failures[#failures + 1] = ("%s: %.6g %s above %.6g"):format(name, metric.value, rule.unit, rule.max)
            end
        end
    end
    table.sort(failures)
    table.sort(unavailable)
    return failures, unavailable
end

return {
    read_json = read_json,
    validate_policy = validate_policy,
    preflight = preflight,
    check = check,
}
