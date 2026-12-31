-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local process = require("snowmoon.core.process")
local root, runner, origin, command = arg[1], arg[2], arg[3], arg[4]
local bench = root .. "/benchmarks/"

local help = [[
Usage: snowmoon bench <command>

  list
  train [CASE|all] [--device cpu|cuda] [--mode check|time|both]
  inference CASE [--plan|--preflight] [--offline] [--output DIR] [--policy FILE]
                 [--hardware PROFILE] [--checkpoint DIR]
                 [--duration-seconds N] [--gpu-sample-ms N] [--gpu GPU-UUID]
  grade RUN_DIR
  compare BASELINE_DIR CANDIDATE_DIR [--metric NAME] [--max-regression-pct N] [--vary FIELD] [--json]
  eval REPORT --policy FILE

Inference uses a standard measurement policy unless you supply a policy file.
Run 'snowmoon bench list' to see available cases.
]]

local function absolute(path)
    if path:sub(1, 1) == "/" then return path end
    return origin .. "/" .. path
end

local function options(index, switches, values)
    local result = {}
    while index <= #arg do
        local name = arg[index]
        assert((switches[name] or values[name]) and result[name] == nil, "unknown or repeated option " .. name)
        if values[name] then
            local value = arg[index + 1]
            assert(value and value ~= "" and value:sub(1, 2) ~= "--", name .. " needs a value")
            result[name], index = value, index + 2
        else
            result[name], index = true, index + 1
        end
    end
    return result
end

local function train()
    local file = assert(io.open(bench .. "train_steps.lua", "r"), "training benchmarks require the source checkout")
    assert(file:close())
    local case = arg[5]
    local preset = case and case:sub(1, 2) ~= "--"
    local opts = options(preset and 6 or 5, {}, { ["--device"] = true, ["--mode"] = true })
    local device, mode = opts["--device"] or "cpu", opts["--mode"] or "both"
    assert(device == "cpu" or device == "cuda", "--device must be cpu or cuda")
    assert(mode == "check" or mode == "time" or mode == "both", "--mode must be check, time, or both")
    local selected = {}
    for _, registered in ipairs(require("benchmarks.train_steps")) do
        if not preset or case == "all" or case == registered.name then selected[#selected + 1] = registered.name end
    end
    assert(#selected > 0, "unknown training case " .. tostring(case))
    local phases = mode == "both" and { "check", "time" } or { mode }
    for _, name in ipairs(selected) do
        for _, phase in ipairs(phases) do
            local status = process.run(runner, { bench .. "train_steps.lua", name, device, phase })
            if status ~= 0 then return status end
        end
    end
    return 0
end

local function inference()
    local case = arg[5]
    assert(case and case:match("^[%w][%w-]*$"), "provide an inference case from 'snowmoon bench list'")
    local opts = options(6, { ["--plan"] = true, ["--preflight"] = true, ["--offline"] = true },
        { ["--output"] = true, ["--policy"] = true, ["--hardware"] = true, ["--checkpoint"] = true,
            ["--duration-seconds"] = true, ["--gpu-sample-ms"] = true, ["--gpu"] = true })
    local function positive_option(name)
        local value = opts[name]
        if not value then return end
        assert(value:match("^[1-9]%d*$"), name .. " requires a positive integer")
        return tonumber(value)
    end
    local plan = require("benchmarks.inference.config").resolve(case, {
        hardware = opts["--hardware"], offline = opts["--offline"],
        checkpoint = opts["--checkpoint"] and absolute(opts["--checkpoint"]),
        duration_seconds = positive_option("--duration-seconds"), gpu_sample_ms = positive_option("--gpu-sample-ms"),
        gpu_uuid = opts["--gpu"],
    })
    local encoded = require("snowmoon.core.json").encode(plan)
    if opts["--plan"] then
        assert(not (opts["--preflight"] or opts["--output"] or opts["--policy"]), "--plan only prints the resolved workload")
        print(encoded)
        return 0
    end
    local args = { "SNOWMOON_BENCH_LUAJIT=" .. absolute(runner), "bash", bench .. "inference/run.sh", "--resolved-plan", encoded }
    if opts["--policy"] then
        args[#args + 1] = "--policy"
        args[#args + 1] = absolute(opts["--policy"])
    else
        args[#args + 1] = "--standard-policy"
    end
    if opts["--preflight"] then args[#args + 1] = "--preflight" end
    if opts["--output"] then args[#args + 1] = absolute(opts["--output"]) end
    return process.run("env", args)
end

local function compare()
    assert(arg[5] and arg[6] and arg[5]:sub(1, 2) ~= "--" and arg[6]:sub(1, 2) ~= "--",
        "compare requires baseline and candidate run directories")
    local opts = options(7, { ["--json"] = true }, { ["--metric"] = true, ["--max-regression-pct"] = true, ["--vary"] = true })
    local limit = tonumber(opts["--max-regression-pct"])
    assert(not opts["--max-regression-pct"] or limit, "--max-regression-pct needs a number")
    local ok, report, status = pcall(require("benchmarks.inference.compare"), absolute(arg[5]), absolute(arg[6]),
        { metric = opts["--metric"], limit = limit, vary = opts["--vary"] })
    if not ok then
        io.stderr:write("snowmoon bench compare: " .. tostring(report) .. "\n")
        return 2
    end
    if opts["--json"] then
        print(require("snowmoon.core.json").encode(report))
    else
        print(("%s | captured CUDA environment %s"):format(report.case, report.host_match))
        if report.varied then
            print(("Varied %s: %s -> %s"):format(report.varied.field, report.varied.baseline, report.varied.candidate))
        end
        if report.baseline_policy ~= "saved" or report.candidate_policy ~= "saved" then
            print("Using the standard policy for run directories without a saved policy.")
        end
        if not report.baseline_policy_ok or not report.candidate_policy_ok then print("At least one run failed its measurement policy.") end
        print(("%-17s %7s  %-23s %12s %12s %-8s %9s %s"):format("Runtime", "Context", "Metric", "Baseline", "Candidate", "Unit", "Samples", "Worse by"))
        for _, row in ipairs(report.rows) do
            local change = row.regression_pct and ("%+.2f%%"):format(row.regression_pct) or "n/a"
            local samples = ("%d/%d"):format(row.baseline_samples, row.candidate_samples)
            print(("%-17s %7d  %-23s %12.6g %12.6g %-8s %9s %s"):format(row.runtime, row.prompt_tokens, row.metric,
                row.baseline, row.candidate, row.unit, samples, change))
        end
        if report.limit_pct then print(("Regression limit %.3g%%: %s"):format(report.limit_pct, report.ok and "PASS" or "FAIL")) end
    end
    return status
end

local function main()
    if not command or command == "--help" or command == "-h" then io.write(help); return 0 end
    if command == "list" then
        assert(#arg == 4, "list takes no arguments")
        local training = io.open(bench .. "train_steps.lua", "r")
        if training then
            assert(training:close())
            for _, case in ipairs(require("benchmarks.train_steps")) do print("train " .. case.name) end
        end
        for _, case in ipairs(require("benchmarks.inference.config").cases) do print("inference " .. case.name) end
        return 0
    end
    if command == "train" then return train() end
    if command == "inference" then return inference() end
    if command == "compare" then return compare() end
    if command == "grade" then
        assert(#arg == 5, "grade requires a run directory")
        return process.run(runner, { bench .. "inference/contract_run.lua", "grade", absolute(arg[5]) })
    end
    if command == "eval" then
        local opts = options(6, {}, { ["--policy"] = true })
        assert(arg[5] and opts["--policy"], "eval requires a choice report and --policy FILE")
        local contract = require("benchmarks.contract")
        local policy = contract.read_json(absolute(opts["--policy"]))
        contract.validate_policy(policy)
        local result = require("benchmarks.import_choice_eval")(absolute(arg[5]), policy.case, "snowmoon")
        local failures, unavailable = contract.check(policy, result)
        print(require("snowmoon.core.json").encode({ result = result, failures = failures,
            unavailable = unavailable, ok = #failures == 0 }))
        return #failures == 0 and 0 or 1
    end
    error("unknown benchmark command " .. command .. ". Run 'snowmoon bench --help'.", 0)
end

local ok, status = pcall(main)
if not ok then
    io.stderr:write("snowmoon bench: " .. tostring(status) .. "\n")
    os.exit(64)
end
os.exit(status)
