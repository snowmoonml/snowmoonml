-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")

local performance = {}

local function object(values) return setmetatable(values or {}, json.object) end

local function finite(value, label)
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
        label .. " must be a finite number")
    return value
end

local function exact_integer(value, label, minimum)
    assert(type(value) == "number" and value == value and value < 2^53
        and value == math.floor(value) and value >= minimum,
        label .. " must be an exact integer >= " .. tostring(minimum))
    return value
end

local function validate_keys(value, allowed, label)
    assert(type(value) == "table", label .. " must be a table")
    for key in pairs(value) do
        assert(allowed[key], "unknown " .. label .. " field: " .. tostring(key))
    end
end

function performance.training_flops(options)
    validate_keys(options, {
        parameters = true, tokens = true, parameter_definition = true,
    }, "training_flops option")
    local parameters = exact_integer(options.parameters, "training_flops parameters", 1)
    local tokens = exact_integer(options.tokens, "training_flops tokens", 0)
    local definition = options.parameter_definition
    if definition == nil then definition = "unspecified" end
    assert(type(definition) == "string" and definition ~= "",
        "training_flops parameter_definition must be a nonempty string")
    local flops = 6 * parameters * tokens
    finite(flops, "training_flops flops")
    return object({
        estimator = "6ND",
        factor = 6,
        parameters = parameters,
        tokens = tokens,
        parameter_definition = definition,
        flops = flops,
    })
end

local function denominator(achieved_tflops, tflops, source, default_source, label)
    if tflops == nil then
        assert(source == nil, label .. "_source requires " .. label .. "_tflops")
        return object({ available = false, reason = "not-provided" })
    end
    finite(tflops, label .. "_tflops")
    assert(tflops > 0, label .. "_tflops must be positive")
    if source == nil then source = default_source end
    assert(type(source) == "string" and source ~= "",
        label .. "_source must be a nonempty string")
    return object({
        available = true,
        tflops = tflops,
        source = source,
        mfu_percent = 100 * achieved_tflops / tflops,
    })
end

function performance.training_efficiency(options)
    validate_keys(options, {
        parameters = true, tokens = true, seconds = true, parameter_definition = true,
        theoretical_peak_tflops = true, theoretical_source = true,
        kernel_ceiling_tflops = true, kernel_source = true,
    }, "training_efficiency option")
    local seconds = finite(options.seconds, "training_efficiency seconds")
    assert(seconds > 0, "training_efficiency seconds must be positive")
    local flops = performance.training_flops({
        parameters = options.parameters,
        tokens = options.tokens,
        parameter_definition = options.parameter_definition,
    })
    local tokens = flops.tokens
    local achieved_tflops = flops.flops / seconds / 1e12
    local tokens_per_sec = tokens / seconds
    finite(achieved_tflops, "training_efficiency achieved_tflops")
    finite(tokens_per_sec, "training_efficiency tokens_per_sec")
    return object({
        estimator = "6ND",
        factor = 6,
        parameters = flops.parameters,
        tokens = tokens,
        parameter_definition = flops.parameter_definition,
        seconds = seconds,
        flops = flops.flops,
        achieved_tflops = achieved_tflops,
        tokens_per_sec = tokens_per_sec,
        mfu = object({
            theoretical = denominator(achieved_tflops, options.theoretical_peak_tflops,
                options.theoretical_source, "caller-provided", "theoretical_peak"),
            kernel_ceiling = denominator(achieved_tflops, options.kernel_ceiling_tflops,
                options.kernel_source, "caller-provided", "kernel_ceiling"),
        }),
    })
end

return performance
