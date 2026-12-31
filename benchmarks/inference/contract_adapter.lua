-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local contract = require("benchmarks.contract")
local metrics = require("benchmarks.inference.contract_metrics")

local runtime_names = { packed = "Snowmoon", separate = "Snowmoon", torch = "PyTorch",
    libtorch = "LibTorch", ["libtorch-static"] = "LibTorch" }

local function positive_integer(value)
    return type(value) == "number" and value > 0 and value < 2 ^ 53 and value % 1 == 0
end

local adapter = {}

function adapter.runtimes(source)
    assert(source.schema_version == 1, "unsupported inference runner plan")
    assert(source.measurement_version == nil or source.measurement_version == metrics.version, "unsupported inference measurement version")
    assert(source.libtorch == 0 or source.libtorch == 1, "invalid LibTorch setting")
    local runtimes = (source.duration_seconds or 0) > 0 and { "torch", "packed" } or { "torch", "separate", "packed" }
    if source.libtorch == 1 then
        runtimes[#runtimes + 1] = "libtorch"
        runtimes[#runtimes + 1] = "libtorch-static"
    end
    return runtimes
end

function adapter.describe(source, runtime, context)
    local enabled = false
    for _, name in ipairs(adapter.runtimes(source)) do
        if name == runtime then enabled = true end
    end
    assert(enabled, "inference plan does not enable runtime " .. runtime)
    for _, field in ipairs({ "case", "model", "checkpoint_revision" }) do
        assert(type(source[field]) == "string" and source[field]:match("%S"), "invalid inference plan " .. field)
    end
    assert(positive_integer(source.trials), "invalid planned trial count")
    assert(positive_integer(source.generated) and source.generated >= 2, "invalid planned generation length")
    assert(positive_integer(context), "invalid prompt length")
    local found = false
    for _, value in ipairs(source.contexts) do
        if value == context then found = true end
    end
    assert(found, "inference plan does not include prompt length " .. context)
    local inputs = setmetatable({ model = source.model, checkpoint_revision = source.checkpoint_revision,
        prompt_tokens = context, generated_tokens = source.generated }, json.object)
    if (source.duration_seconds or 0) > 0 then inputs.duration_seconds = source.duration_seconds end
    if (source.gpu_sample_ms or 0) > 0 then inputs.gpu_sample_ms = source.gpu_sample_ms end
    return setmetatable({ schema = "snowmoon.benchmark.plan.v1", case = source.case, runtime = runtime,
        inputs = inputs, metrics = metrics.describe(source.trials, source.duration_seconds, source.gpu_sample_ms) }, json.object)
end

function adapter.matrix(source, directory)
    assert(getmetatable(source.contexts) == json.array and #source.contexts > 0, "inference plan has no contexts")
    local runtimes, cells, seen = adapter.runtimes(source), {}, {}
    for context_index, context in ipairs(source.contexts) do
        assert(positive_integer(context) and not seen[context], "invalid or duplicate context in inference plan")
        seen[context] = true
        for runtime_index, runtime in ipairs(runtimes) do
            cells[#cells + 1] = { plan = adapter.describe(source, runtime, context),
                prefix = ("%s/%d-%s"):format(directory, context, runtime), first_context = context_index == 1,
                last_runtime = runtime_index == #runtimes }
        end
    end
    return cells
end

function adapter.jobs(source, directory, checkpoint, runner)
    local cells = adapter.matrix(source, directory)
    local jobs, bench = {}, "benchmarks/inference/"
    local sdk = directory .. "/libtorch-sdk"
    if source.libtorch == 1 then
        jobs[1] = { name = "Build LibTorch reference", output = directory .. "/libtorch-build.log",
            command = { "timeout", "110s", "python3", bench .. "references/prepare_libtorch.py", checkpoint, sdk } }
    end
    local generated, trials = tostring(source.generated), tostring(source.trials)
    local duration = source.duration_seconds or 0
    local sample_ms = source.gpu_sample_ms or 0
    local settings = { "SMOLLM_VARIANT=" .. source.variant, "SMOLLM_GENERATED=" .. generated, "SMOLLM_TRIALS=" .. trials,
        "SMOLLM_CHUNK=" .. source.snowmoon_prefill_chunk, "SMOLLM_DIRECT_BF16_GEMM=" .. source.direct_bf16_gemm,
        "SMOLLM_FAST_GATE=" .. source.fast_gate, "SMOLLM_KV_PREALLOCATE=" .. source.snowmoon_kv_preallocate,
        "SMOLLM_COLD_CACHE=" .. source.snowmoon_cold_cache, "SMOLLM_SOAK_MS=0", "SMOLLM_SUSTAINED_MS=" .. (duration * 1000) }
    for _, cell in ipairs(cells) do
        local runtime, context = cell.plan.runtime, tostring(cell.plan.inputs.prompt_tokens)
        local probe = duration == 0 and cell.first_context and (directory .. "/" .. runtime .. ".logits.json")
        local trace = source.trace_tokens == 1 and (cell.prefix .. ".tokens.json") or ""
        local args = { "env", "-u", "SMOLLM_PROBE", "SMOLLM_TOKEN_TRACE=" .. trace }
        local command
        if runtime == "torch" then
            command = { "python3", bench .. "references/torch_reference.py", checkpoint, context,
                "--trials", trials, "--generated", generated }
            if probe then command[#command + 1], command[#command + 2] = "--probe", probe end
        elseif runtime_names[runtime] == "Snowmoon" then
            command = { runner, bench .. "long_context.lua", checkpoint .. "/model.safetensors.index.json",
                "bf16-fast", context, "-" }
            if runtime == "packed" then command[#command + 1] = runtime end
            if probe then args[#args + 1] = "SMOLLM_PROBE=" .. probe end
        else
            -- Pass the cache mode directly to the child without changing other adapters' environment.
            args[#args + 1] = "LIBTORCH_STATIC_CACHE=" .. (runtime == "libtorch-static" and "1" or "0")
            command = { sdk .. "/libtorch-reference", sdk .. "/mistral.weights", checkpoint, context, generated, trials }
            if probe then command[#command + 1] = probe end
        end
        for _, value in ipairs(settings) do args[#args + 1] = value end
        args[#args + 1] = "SMOLLM_FIXED_DECODE=0"
        for _, value in ipairs({ "timeout", "--kill-after=10s", (420 + duration) .. "s" }) do args[#args + 1] = value end
        for _, value in ipairs(command) do args[#args + 1] = value end
        if sample_ms > 0 then
            local uuid = assert(os.getenv("SNOWMOON_SAMPLE_GPU_UUID") or source.gpu_uuid, "GPU sampler requires a selected device")
            local wrapper = { "bash", bench .. "sample_gpu.sh", uuid, tostring(sample_ms), cell.prefix }
            for _, value in ipairs(args) do wrapper[#wrapper + 1] = value end
            args = wrapper
        end
        jobs[#jobs + 1] = { name = runtime .. " " .. context, output = cell.prefix .. ".jsonl",
            stderr = cell.prefix .. ".stderr.log", command = args }
        if duration > 0 then
            jobs[#jobs + 1] = { name = "Summarize " .. runtime .. " " .. context, output = cell.prefix .. ".summary.json",
                command = { runner, bench .. "summarize_sustained.lua", cell.prefix .. ".jsonl", context,
                    generated, tostring(duration * 1000), trials } }
        elseif cell.last_runtime then
            jobs[#jobs + 1] = { name = "Summarize " .. context, output = directory .. "/" .. context .. "-summary.json",
                command = { runner, bench .. "summarize.lua", directory, context, generated, trials } }
        end
    end
    return jobs
end

function adapter.result(source, plan, path)
    local runtime = plan.runtime
    local trials = {}
    local file = assert(io.open(path, "r"))
    for line in file:lines() do
        local ok, row = pcall(json.decode, line)
        if not ok or getmetatable(row) ~= json.object then
            file:close()
            error("invalid JSON object in " .. path, 0)
        end
        if row.trial ~= nil then trials[#trials + 1] = row end
    end
    assert(file:close())
    local duration = source.duration_seconds or 0
    if duration > 0 then
        assert(#trials >= source.trials, ("%s: expected at least %d trials, found %d"):format(path, source.trials, #trials))
    else
        assert(#trials == source.trials, ("%s: expected %d trials, found %d"):format(path, source.trials, #trials))
    end
    for _, row in ipairs(trials) do
        assert(row.runtime == runtime_names[runtime], "unexpected runtime in " .. path)
        assert(row.decode_input == nil, "fixed-token diagnostic cannot be graded as greedy inference: " .. path)
        if row.runtime == "Snowmoon" then
            assert(row.precision == "bf16-fast" and row.projections == runtime
                and row.prefill_chunk == source.snowmoon_prefill_chunk
                and row.kv_preallocate == source.snowmoon_kv_preallocate
                and row.cold_cache == source.snowmoon_cold_cache, "unexpected Snowmoon configuration in " .. path)
        else
            assert(row.precision == "bfloat16", "unexpected reference precision in " .. path)
            if row.runtime == "LibTorch" then
                assert(row.cache == (runtime == "libtorch-static" and "preallocated" or "dynamic"),
                    "unexpected LibTorch cache mode in " .. path)
            end
        end
    end
    local sample_ms = source.gpu_sample_ms or 0
    local summary = metrics.summarize(trials, plan.inputs.prompt_tokens, plan.inputs.generated_tokens, duration, sample_ms)
    if sample_ms > 0 then metrics.read_gpu(summary, (path:gsub("%.jsonl$", ".gpu.csv"))) end
    return setmetatable({ schema = "snowmoon.benchmark.result.v1", case = plan.case, runtime = runtime, inputs = plan.inputs,
        source = path, metrics = summary }, json.object)
end

function adapter.standard_policy(source)
    assert(source.case ~= "custom" and #source.contexts == 1, "the standard policy requires one named case")
    local plan = adapter.describe(source, "torch", source.contexts[1])
    for _, metric in pairs(plan.metrics) do
        metric.samples = nil
        metric.min_samples = metric.population == "polls" and 2 or 3
    end
    if plan.metrics.measured_request_time then plan.metrics.measured_request_time.min = source.duration_seconds * 1000 end
    if not plan.metrics.device_memory_peak then
        plan.metrics.device_memory_spike = setmetatable({ unit = "By", scope = "sampled_device_memory_above_ready_baseline",
            aggregation = "max", population = "polls", min_samples = 3, optional = true }, json.object)
    end
    return setmetatable({ schema = "snowmoon.benchmark.policy.v1", case = plan.case, inputs = plan.inputs,
        metrics = plan.metrics }, json.object)
end

function adapter.evaluate(operation, directory, source, policy)
    policy = policy or contract.read_json(directory .. "/policy.json")
    contract.validate_policy(policy)

    local cells = setmetatable({}, json.array)
    local exit_status = 0
    for _, scheduled in ipairs(adapter.matrix(source, directory)) do
        local plan = scheduled.plan
        local cell = { runtime = plan.runtime, prompt_tokens = plan.inputs.prompt_tokens }
        local ok, err = pcall(function()
            if operation == "preflight" then
                cell.plan = plan
                cell.failures, cell.unavailable = contract.preflight(policy, plan)
            else
                cell.result = adapter.result(source, plan, scheduled.prefix .. ".jsonl")
                cell.failures, cell.unavailable = contract.check(policy, cell.result)
            end
            cell.ok = #cell.failures == 0
        end)
        if not ok then
            cell.ok, cell.error = false, tostring(err)
            exit_status = 2
        elseif not cell.ok then
            exit_status = math.max(exit_status, 1)
        end
        cells[#cells + 1] = cell
    end
    return { schema = "snowmoon.benchmark.inference_run.v1", phase = operation,
        case = source.case, measurement_version = source.measurement_version,
        ok = exit_status == 0, cells = cells }, exit_status
end

return adapter
