-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local contract = require("benchmarks.contract")
local adapter = require("benchmarks.inference.contract_adapter")
local operation, directory = unpack(arg)

if operation == "resolve" or operation == "environment" or operation == "list" or operation == "dry-run" then
    local config = require("benchmarks.inference.config")
    local ok, problem = pcall(function()
        if operation == "resolve" then
            print(json.encode(config.resolve(arg[2])))
        elseif operation == "list" then
            print("# Name          Variant    Context  Generated  LibTorch")
            for _, case in ipairs(config.cases) do
                print(("%-16s%-11s%-9d%-11d%d"):format(case.name, case.variant, case.context, case.generated, case.libtorch))
            end
        else
            local plan = json.decode(assert(io.read("*a")))
            local bootstrap = config.bootstrap(plan)
            if operation == "environment" then
                for key, value in pairs(bootstrap) do print(key .. "=" .. value) end
            else
                print(("Image: %s. Hardware profile: %s. Model: %s. Contexts: %s. Trials: %d. Generated tokens: %d.")
                    :format(plan.image, plan.hardware_profile, plan.model, table.concat(plan.contexts, " "), plan.trials, plan.generated))
                print("CUDA smoke tests; BF16 Snowmoon separate, packed, and PyTorch SDPA; 512-token logit parity.")
                if plan.libtorch == 1 then print("LibTorch SDPA with dynamic and preallocated KV caches.") end
                if plan.profile == 1 and bootstrap.profile_context > 0 then
                    print("Separate decode profiles at " .. bootstrap.profile_context .. ".")
                end
            end
        end
    end)
    if not ok then io.stderr:write(tostring(problem) .. "\n"); os.exit(2) end
    os.exit(0)
end

local function run()
    local checkpoint, runner, log_stderr = arg[3], arg[4], arg[5]
    assert(#arg == 5 and (log_stderr == "0" or log_stderr == "1"), "expected run RUN_DIR CHECKPOINT LUAJIT LOG_STDERR")
    local process = require("snowmoon.core.process")
    local source = contract.read_json(directory .. "/plan.json")
    for _, job in ipairs(adapter.jobs(source, directory, checkpoint, runner)) do
        print(job.name)
        io.flush()
        -- The script handles redirection only. Paths and the command remain distinct arguments.
        local args = { "-o", "pipefail", "-c", [[
            output=$1
            errors=$2
            shift 2
            if [ -n "$errors" ]; then "$@" 2> "$errors"; else "$@"; fi | tee "$output"
        ]], "snowmoon-bench", job.output, log_stderr == "1" and job.stderr or "" }
        for _, value in ipairs(job.command) do args[#args + 1] = value end
        local status = process.run("bash", args)
        if status ~= 0 then
            io.stderr:write(("Benchmark job %s exited %d. See %s\n"):format(job.name, status,
                log_stderr == "1" and job.stderr or job.output))
            return status
        end
    end
    return 0
end

if operation == "run" then
    local ok, result = pcall(run)
    if not ok then io.stderr:write(tostring(result) .. "\n"); os.exit(2) end
    os.exit(result)
end

local function evaluate()
    assert(#arg == 2 and (operation == "policy" or operation == "preflight" or operation == "grade"),
        "expected policy|preflight|grade RUN_DIR")
    local source = contract.read_json(directory .. "/plan.json")
    assert(getmetatable(source.contexts) == json.array and #source.contexts > 0, "inference plan has no contexts")
    if operation == "policy" then
        return adapter.standard_policy(source), 0
    end
    return adapter.evaluate(operation, directory, source)
end

local ok, output, status = pcall(evaluate)
if not ok then
    print(json.encode({ schema = "snowmoon.benchmark.inference_run.v1", phase = operation,
        ok = false, error = tostring(output) }))
    os.exit(2)
end
print(json.encode(output))
os.exit(status)
