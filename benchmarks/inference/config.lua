-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local measurement_version = require("benchmarks.inference.contract_metrics").version
local config = {}

config.cases = {
    { name = "smollm3-8k", variant = "3b", context = 8192, generated = 512, libtorch = 0 },
    { name = "smollm3-32k", variant = "3b", context = 32768, generated = 512, libtorch = 0 },
    { name = "mistral-2k", variant = "mistral7b", context = 2048, generated = 1024, libtorch = 1 },
    { name = "mistral-2k-4k", variant = "mistral7b", context = 2048, generated = 4096, libtorch = 1 },
    { name = "mistral-8k", variant = "mistral7b", context = 8192, generated = 1024, libtorch = 1 },
    { name = "mistral-24k", variant = "mistral7b", context = 24576, generated = 1024, libtorch = 1 },
    { name = "mistral-24k-4k", variant = "mistral7b", context = 24576, generated = 4096, libtorch = 1 },
}

local models = {
    ["3b"] = { id = "HuggingFaceTB/SmolLM3-3B", revision = "fcdab600285a1a9288ed2b08a38e2499bb9cca79",
        checkpoint = "build/smollm3-checkpoint", manifest = "smollm3.sha256", contexts = "8192 32768", profile_context = 32768 },
    mistral7b = { id = "mistralai/Mistral-7B-v0.3", revision = "7e728d76bdbc28c23c0ff5de71bf45663be9ff36",
        checkpoint = "build/mistral7b", manifest = "mistral7b.sha256", contexts = "8192", profile_context = 8192 },
}

local hosts = {
    cuda = { name = "", capability = "", min_total_mib = 0, min_free_mib = 0 },
    rtx4090 = { name = "RTX 4090", capability = "8.9", min_total_mib = 45000, min_free_mib = 36864 },
}
local torch_version, cuda_version = "2.8.0", "12.8"
local image = ("pytorch/pytorch:%s-cuda%s-cudnn9-devel"):format(torch_version, cuda_version)
local allowed_context = { [2048] = true, [4096] = true, [8192] = true, [16384] = true, [24576] = true, [32768] = true }
local flags = {
    direct_bf16_gemm = { "SMOLLM_DIRECT_BF16_GEMM", 0 }, fast_gate = { "SMOLLM_FAST_GATE", 1 },
    offline = { "SMOLLM_OFFLINE", 0 }, profile = { "SMOLLM_PROFILE", 0 }, trace_tokens = { "SMOLLM_TRACE_TOKENS", 0 },
    snowmoon_kv_preallocate = { "SMOLLM_KV_PREALLOCATE", 0 }, snowmoon_cold_cache = { "SMOLLM_COLD_CACHE", 0 },
}

local function setting(name, default)
    local value = os.getenv(name)
    if value == nil or value == "" then return default end
    return value
end

local function find_case(name)
    for _, case in ipairs(config.cases) do
        if case.name == name then return case end
    end
    error("Unknown benchmark case: " .. tostring(name) .. " (see --list)", 0)
end

local function integer(value, name)
    assert(type(value) == "number" and value >= 1 and value <= 999999999 and value % 1 == 0, "Invalid " .. name)
end

local function nonnegative_integer(value, name)
    if value ~= 0 then integer(value, name) end
end

local function read_integer(name, default)
    local value = tostring(setting(name, default))
    assert(value:match("^[1-9]%d*$"), "Invalid " .. name)
    return tonumber(value)
end

local function read_flag(name, default, message)
    local value = tostring(setting(name, default))
    assert(value == "0" or value == "1", message or name .. " must be 0 or 1")
    return tonumber(value)
end

local function validate(plan)
    assert(plan.schema_version == 1, "unsupported inference runner plan")
    assert(plan.measurement_version == measurement_version, "unsupported inference measurement version")
    local model = assert(models[plan.variant], "Unsupported variant " .. tostring(plan.variant))
    local host = assert(hosts[plan.hardware_profile], "Unsupported hardware profile: " .. tostring(plan.hardware_profile))
    assert(plan.model == model.id and plan.checkpoint_revision == model.revision and plan.image == image,
        "inference plan model, revision, or image differs from catalog")
    for field, metadata in pairs(flags) do
        assert(plan[field] == 0 or plan[field] == 1, metadata[1] .. " must be 0 or 1")
    end
    assert(plan.libtorch == 0 or (plan.libtorch == 1 and plan.variant == "mistral7b"),
        "SMOLLM_LIBTORCH=1 requires SMOLLM_VARIANT=mistral7b")
    integer(plan.generated, "SMOLLM_GENERATED")
    integer(plan.trials, "SMOLLM_TRIALS")
    integer(plan.snowmoon_prefill_chunk, "SMOLLM_CHUNK")
    nonnegative_integer(plan.duration_seconds, "duration in seconds")
    nonnegative_integer(plan.gpu_sample_ms, "GPU sample interval in milliseconds")
    if plan.gpu_uuid then
        assert(type(plan.gpu_uuid) == "string", "--gpu requires a physical NVIDIA GPU UUID")
        local a, b, c, d, e = plan.gpu_uuid:match("^GPU%-(%x+)%-(%x+)%-(%x+)%-(%x+)%-(%x+)$")
        assert(a and #a == 8 and #b == 4 and #c == 4 and #d == 4 and #e == 12,
            "--gpu requires a physical NVIDIA GPU UUID")
    end
    assert(plan.generated >= 2, "SMOLLM_GENERATED must be at least 2")
    assert(getmetatable(plan.contexts) == json.array and #plan.contexts > 0, "Specify at least one context size")
    local seen = {}
    for _, context in ipairs(plan.contexts) do
        assert(allowed_context[context], "Unsupported context " .. tostring(context))
        assert(not seen[context], "Repeated context " .. context)
        seen[context] = true
        if plan.variant == "mistral7b" then
            assert(context + plan.generated <= 32768, "Mistral prompt and generation exceed its 32768-token context")
        end
    end
    if plan.case ~= "custom" then
        local case = find_case(plan.case)
        assert(plan.variant == case.variant and #plan.contexts == 1 and plan.contexts[1] == case.context
            and plan.generated == case.generated,
            "inference plan does not match its named case")
    end
    assert(type(plan.checkpoint_directory) == "string" and plan.checkpoint_directory ~= ""
        and not plan.checkpoint_directory:find("[\r\n%z]"), "invalid checkpoint directory")
    assert(type(plan.gpu) == "table", "inference plan is missing GPU requirements")
    for key, value in pairs(host) do assert(plan.gpu[key] == value, "inference plan GPU requirements differ from catalog") end
    return model, seen
end

function config.resolve(name, options)
    options = options or {}
    local case = name and name ~= "" and find_case(name)
    local variant = case and case.variant or setting("SMOLLM_VARIANT", "3b")
    local model = assert(models[variant], "Unsupported variant " .. variant)
    local hardware = options.hardware or setting("SMOLLM_HARDWARE", "cuda")
    local host = assert(hosts[hardware], "Unsupported hardware profile: " .. hardware .. " (expected cuda or rtx4090)")
    local duration = options.duration_seconds or 0
    nonnegative_integer(duration, "duration in seconds")
    local contexts = setmetatable({}, json.array)
    if case then
        contexts[1] = case.context
    else
        local lengths = setting("SMOLLM_CONTEXTS", model.contexts)
        assert(not lengths:find("[\r\n]"), "List context sizes on a single line")
        for token in lengths:gmatch("%S+") do
            local n = tonumber(token)
            assert(n and tostring(n) == token and allowed_context[n], "Unsupported context " .. token)
            contexts[#contexts + 1] = n
        end
    end
    local plan = { schema_version = 1, measurement_version = measurement_version, case = case and case.name or "custom", variant = variant,
        hardware_profile = hardware, gpu = host, image = image, model = model.id, checkpoint_revision = model.revision,
        checkpoint_directory = options.checkpoint or setting("SMOLLM_CHECKPOINT_DIR", model.checkpoint), contexts = contexts,
        generated = case and case.generated or read_integer("SMOLLM_GENERATED", 512), trials = read_integer("SMOLLM_TRIALS", 3),
        duration_seconds = duration, gpu_sample_ms = options.gpu_sample_ms or 0, gpu_uuid = options.gpu_uuid,
        snowmoon_prefill_chunk = read_integer("SMOLLM_CHUNK", duration > 0 and 4096 or 512),
        libtorch = read_flag("SMOLLM_LIBTORCH", case and case.libtorch or 0, "SMOLLM_LIBTORCH=1 requires SMOLLM_VARIANT=mistral7b") }
    for field, metadata in pairs(flags) do
        local sustained_default = field == "direct_bf16_gemm" or field == "snowmoon_kv_preallocate" or field == "snowmoon_cold_cache"
        local default = duration > 0 and sustained_default and 1 or metadata[2]
        plan[field] = field == "offline" and options.offline and 1 or read_flag(metadata[1], default)
    end
    validate(plan)
    return plan
end

-- The Bash host bootstrap consumes literal key/value lines without sourcing or evaluating them.
function config.bootstrap(plan)
    local model, contexts = validate(plan)
    return {
        repository = model.id, revision = model.revision, manifest = "benchmarks/inference/config/" .. model.manifest,
        profile_context = contexts[model.profile_context] and model.profile_context or 0,
        profile = plan.profile, offline = plan.offline, checkpoint = plan.checkpoint_directory,
        PYTORCH_VERSION = torch_version, PYTORCH_CUDA = cuda_version, GPU_NAME = plan.gpu.name, GPU_CAPABILITY = plan.gpu.capability,
        GPU_MIN_TOTAL_MIB = plan.gpu.min_total_mib, GPU_MIN_FREE_MIB = plan.gpu.min_free_mib,
        SMOLLM_VARIANT = plan.variant, gpu_sample_ms = plan.gpu_sample_ms, gpu_uuid = plan.gpu_uuid or "",
        SMOLLM_CHUNK = plan.snowmoon_prefill_chunk, SMOLLM_DIRECT_BF16_GEMM = plan.direct_bf16_gemm,
        SMOLLM_FAST_GATE = plan.fast_gate,
    }
end

return config
