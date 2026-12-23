-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Phase 0B regression checker. Usage:
--   luajit benchmarks/phase0b/regression.lua check ACCEPTED.log CANDIDATE.log cpu|cuda
--   luajit benchmarks/phase0b/regression.lua accept CANDIDATE.log NEW_ACCEPTED.log --confirm-accepted-change
-- Accepted and candidate records are kept separate; `accept` never overwrites an
-- existing accepted path and requires the explicit confirmation flag.

local policy = require("benchmarks.phase0b.regression_policy")
local now = require("benchmarks.clock")

local function fail(message) error(message, 0) end

local function read_log(path)
    local file = assert(io.open(path, "r"), "cannot read benchmark log: " .. tostring(path))
    local records = {}
    for line in file:lines() do
        if line:sub(1, 8) == "PHASE0B " then
            local tokens = {}
            for token in line:gmatch("%S+") do tokens[#tokens + 1] = token end
            local category = tokens[2]
            local fields = {}
            for index = 3, #tokens do
                local key, value = tokens[index]:match("^([%w_]+)=(.*)$")
                if key then
                    local number = tonumber(value)
                    fields[key] = number ~= nil and number or value
                end
            end
            assert(category and not records[category], "duplicate or missing PHASE0B category: " .. tostring(category))
            records[category] = fields
        end
    end
    file:close()
    return records
end

local function require_records(records, label)
    for _, category in ipairs({ "micro_result", "train_result", "train_timing_median_ms",
        "resume_result", "inference_result", "inference_timing_median_ms" }) do
        assert(type(records[category]) == "table", label .. " missing PHASE0B " .. category)
    end
end

local function check_correctness(records, label)
    local train, resume, inference = records.train_result, records.resume_result, records.inference_result
    assert(train.passed_loss_decrease == "true", label .. " training loss did not decrease")
    assert(train.validation_final < train.validation_initial, label .. " validation loss did not decrease")
    assert(train.train_final_avg < train.train_initial_avg, label .. " training loss average did not decrease")
    assert(resume.passed == "true" and resume.steps == 12, label .. " checkpoint resume failed")
    for _, field in ipairs({ "parameter_max_error", "optimizer_max_error", "loss_error", "validation_error" }) do
        assert(resume[field] <= resume.tolerance, label .. " resume " .. field .. " exceeded tolerance")
    end
    assert(inference.passed == "true", label .. " KV-cache inference failed")
    assert(inference.parity_max_error <= inference.tolerance, label .. " KV-cache parity exceeded tolerance")
    assert(inference.reference_max_error <= inference.tolerance, label .. " KV-cache reference exceeded tolerance")
end

local lower_metrics = {
    { "micro_result", "add_ms" }, { "micro_result", "matmul_ms" }, { "micro_result", "sum_axis2_ms" },
    { "train_timing_median_ms", "forward" }, { "train_timing_median_ms", "backward" },
    { "train_timing_median_ms", "optimizer" }, { "train_timing_median_ms", "total_step" },
    { "inference_timing_median_ms", "prefill" }, { "inference_timing_median_ms", "decode_per_token" },
}
local higher_metrics = {
    { "train_timing_median_ms", "tokens_per_sec" },
    { "inference_timing_median_ms", "prefill_tokens_per_sec" },
    { "inference_timing_median_ms", "decode_tokens_per_sec" },
}

local function check_performance(accepted, candidate, device)
    assert(type(policy[device]) == "table", "missing regression policy for device " .. tostring(device))
    local limits = policy[device]
    local regressions = {}
    local function check_one(category, metric, higher)
        local key = category .. "." .. metric
        local allowed = limits[key]
        assert(type(allowed) == "number" and allowed >= 0, "missing regression allowance for " .. key)
        local baseline, actual = accepted[category][metric], candidate[category][metric]
        assert(type(baseline) == "number" and type(actual) == "number", "missing numeric metric " .. key)
        local ratio = actual / baseline
        local allowed_ratio = higher and (1 / (1 - allowed)) or (1 + allowed)
        if higher then
            -- Throughput may drop by at most `allowed` fraction of the baseline.
            if ratio < 1 - allowed then
                regressions[#regressions + 1] = ("%s: accepted=%.6g candidate=%.6g drop=%.2f%% allowed=%.2f%%")
                    :format(key, baseline, actual, (1 - ratio) * 100, allowed * 100)
            end
        elseif ratio > 1 + allowed then
            regressions[#regressions + 1] = ("%s: accepted=%.6g candidate=%.6g slowdown=%.2f%% allowed=%.2f%%")
                :format(key, baseline, actual, (ratio - 1) * 100, allowed * 100)
        end
    end
    for _, item in ipairs(lower_metrics) do check_one(item[1], item[2], false) end
    for _, item in ipairs(higher_metrics) do check_one(item[1], item[2], true) end
    if #regressions > 0 then
        fail("performance regression detected:\n  " .. table.concat(regressions, "\n  "))
    end
end

local command, accepted_path, candidate_path, device_or_flag = arg[1], arg[2], arg[3], arg[4]
assert(command == "check" or command == "accept", "usage: regression.lua check ACCEPTED.log CANDIDATE.log cpu|cuda | accept CANDIDATE.log NEW_ACCEPTED.log --confirm-accepted-change")
if command == "check" then
    local device = device_or_flag
    assert(device == "cpu" or device == "cuda", "check requires device cpu or cuda")
    local accepted, candidate = read_log(accepted_path), read_log(candidate_path)
    require_records(accepted, "accepted")
    require_records(candidate, "candidate")
    check_correctness(candidate, "candidate")
    check_performance(accepted, candidate, device)
    print(("PASS PHASE0B regression check device=%s accepted=%s candidate=%s"):format(device, accepted_path, candidate_path))
    return
end
assert(device_or_flag == "--confirm-accepted-change", "accept requires explicit --confirm-accepted-change")
assert(candidate_path and candidate_path ~= accepted_path, "accepted baseline must be a new path; existing record is preserved")
local input = assert(io.open(accepted_path, "r"), "cannot read candidate log")
local existing = input:read("*a")
input:close()
local records = read_log(accepted_path)
require_records(records, "candidate")
check_correctness(records, "candidate")
local probe = io.open(candidate_path, "rb")
if probe then probe:close(); fail("accepted baseline path already exists: " .. tostring(candidate_path)) end
local output = assert(io.open(candidate_path, "w"), "cannot write accepted baseline path: " .. tostring(candidate_path))
output:write(existing)
output:close()
print(("ACCEPTED PHASE0B baseline written to %s at %s; previous records were not modified automatically"):format(candidate_path, os.date("!%Y-%m-%dT%H:%M:%SZ")))
