-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local checkpoint_file = require("snowmoon.core.checkpoint_file")
local fingerprint = require("snowmoon.data.fingerprint")
local json = require("snowmoon.core.json")
local version = require("snowmoon.version")

local provenance = {}

local function object(values) return setmetatable(values or {}, json.object) end

local function exact_integer(value, label, minimum, maximum)
    assert(type(value) == "number" and value == value and value < 2^53
        and value == math.floor(value) and value >= minimum
        and (maximum == nil or value <= maximum),
        label .. " must be an exact integer in range")
    return value
end

local function finite(value, label)
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
        label .. " must be a finite number")
    return value
end

local function json_copy(value, label)
    local ok, encoded = pcall(json.encode, value)
    if not ok then error(label .. " must be JSON-serializable: " .. tostring(encoded), 0) end
    return json.decode(encoded)
end

local function validate_keys(value, allowed, label)
    assert(type(value) == "table", label .. " must be a table")
    for key in pairs(value) do
        assert(allowed[key], "unknown " .. label .. " field: " .. tostring(key))
    end
end

function provenance.config_hash(config)
    assert(type(config) == "table", "config_hash expects a config table")
    local canonical = json.encode(config)
    local done = false
    local digest = fingerprint(function()
        if done then return nil end
        done = true
        return canonical
    end)
    return "snowmoon-config-v1:" .. digest
end

local modifier = 2147483647

local function stream_code(stream)
    if type(stream) == "number" then
        exact_integer(stream, "rank_seed stream", 0, modifier - 1)
        return stream + 1
    end
    assert(type(stream) == "string" and stream ~= "",
        "rank_seed stream must be a nonempty string or nonnegative integer")
    local hash = 0
    for index = 1, #stream do
        hash = (hash * 131 + stream:byte(index)) % (modifier - 1)
    end
    return hash + 1
end

function provenance.rank_seed(seed, rank, world_size, stream)
    exact_integer(seed, "rank_seed seed", 0, modifier - 1)
    exact_integer(world_size, "rank_seed world_size", 1, modifier)
    exact_integer(rank, "rank_seed rank", 0, world_size - 1)
    local code = stream_code(stream)
    local value = ffi.cast("uint64_t", seed) * ffi.cast("uint64_t", 48271)
        + ffi.cast("uint64_t", rank) * ffi.cast("uint64_t", 104729)
        + ffi.cast("uint64_t", code) * ffi.cast("uint64_t", 65521)
    return tonumber(value % ffi.cast("uint64_t", modifier))
end

function provenance.hardware(device, options)
    assert(device == "cpu" or device == "cuda", "hardware device must be cpu or cuda")
    validate_keys(options or {}, { cpu_model = true }, "hardware options")
    local configured_cpu_model = options and options.cpu_model
    if configured_cpu_model ~= nil then
        assert(type(configured_cpu_model) == "string" and configured_cpu_model ~= "",
            "hardware cpu_model must be a nonempty string")
    end
    assert(device == "cpu" or configured_cpu_model == nil,
        "hardware cpu_model is only valid for the CPU device")
    local result = {
        device = device,
        luajit = jit.version,
        os = jit.os,
        arch = jit.arch,
    }
    if device == "cpu" then
        local cpu_model = configured_cpu_model
        if cpu_model == nil then
            local info = io.open("/proc/cpuinfo", "r")
            if info then
                for line in info:lines() do
                    local matched = line:match("^model name%s*:%s*(.-)%s*$")
                    if matched and matched ~= "" then
                        cpu_model = matched
                        break
                    end
                end
                info:close()
            end
        end
        result.cpu_model = cpu_model or "unrecorded"
    else
        local runtime = require("snowmoon.backend.cuda.runtime")
        local info = runtime.describe(runtime.load())
        result.gpu = info.gpu
        result.capability = info.capability
        result.driver = info.driver
        result.runtime = info.runtime
        result.nvrtc = info.nvrtc
    end
    return object(result)
end

function provenance.memory(device)
    assert(device == "cpu" or device == "cuda", "memory device must be cpu or cuda")
    local lua_kb = collectgarbage("count")
    if device == "cpu" then
        local storage = require("snowmoon.core.storage")
        local stats = storage.cpu_stats()
        return object({
            device = "cpu",
            backend = "lua-heap",
            lua_heap_kb = lua_kb,
            current_lua_heap_bytes = lua_kb * 1024,
            peak_available = false,
            peak_scope = "current-lua-heap-sample",
            tensor_allocated_bytes = stats.allocated_bytes,
            tensor_peak_allocated_bytes = stats.peak_allocated_bytes,
            tensor_allocations = stats.allocations,
            tensor_live_allocations = stats.live_allocations,
            tensor_frees = stats.frees,
            tensor_peak_available = true,
            tensor_peak_scope = "process-cumulative-cpu-storage",
        })
    end
    local cuda = require("snowmoon.backend.cuda.device")
    assert(cuda.is_available(), "CUDA memory statistics are unavailable")
    local snapshot = cuda.snapshot()
    local pool = assert(snapshot.pool, "CUDA memory snapshot is missing pool statistics")
    return object({
        device = "cuda",
        backend = "snowmoon-cuda-allocator",
        lua_heap_kb = lua_kb,
        current_lua_heap_bytes = lua_kb * 1024,
        peak_available = true,
        peak_scope = "process-cumulative-allocator",
        allocated_bytes = pool.allocated_bytes,
        reserved_bytes = pool.reserved_bytes,
        cached_bytes = pool.cached_bytes,
        requested_bytes = pool.requested_bytes,
        peak_allocated_bytes = pool.peak_allocated_bytes,
        peak_requested_bytes = pool.peak_requested_bytes,
        peak_reserved_bytes = pool.peak_reserved_bytes,
        device_allocations = pool.device_allocations,
        device_frees = pool.device_frees,
        pressure_retries = pool.pressure_retries,
        device_free_bytes = snapshot.device.free_bytes,
        device_total_bytes = snapshot.device.total_bytes,
    })
end

function provenance.health(device)
    assert(device == "cpu" or device == "cuda", "health device must be cpu or cuda")
    local base = {
        schema = "snowmoon.diagnostics.health.v1",
        device = device,
        luajit = jit.version,
        os = jit.os,
        arch = jit.arch,
    }
    if device == "cpu" then
        base.available = true
        base.status = "ok"
        return object(base)
    end
    local ok, info = pcall(function()
        local runtime = require("snowmoon.backend.cuda.runtime")
        local api = runtime.load()
        local described = runtime.describe(api)
        local free_bytes, total_bytes = api.memory_info()
        return {
            gpu = described.gpu,
            capability = described.capability,
            driver = described.driver,
            runtime = described.runtime,
            nvrtc = described.nvrtc,
            free_bytes = free_bytes,
            total_bytes = total_bytes,
        }
    end)
    if not ok then
        base.available = false
        base.status = "unavailable"
        base.reason = tostring(info)
        return object(base)
    end
    base.available = true
    base.status = "ok"
    for key, value in pairs(info) do base[key] = value end
    return object(base)
end

function provenance.provenance(options)
    assert(type(options) == "table", "provenance options must be a table")
    validate_keys(options, {
        engine_revision = true, config = true, dataset = true, seeds = true,
        rank = true, world_size = true, backend = true, hardware = true,
    }, "provenance option")
    assert(type(options.config) == "table", "provenance requires a config table")
    local config = json_copy(options.config, "provenance config")
    assert(type(options.dataset) == "table", "provenance requires a dataset table")
    local dataset = json_copy(options.dataset, "provenance dataset")
    assert(type(dataset.identity) == "string" and dataset.identity ~= "",
        "provenance dataset requires a nonempty identity string")

    local revision = options.engine_revision
    if revision == nil then
        local env = os.getenv("SNOWMOON_ENGINE_REVISION")
        if env ~= nil and env ~= "" then revision = env end
    end
    if revision == nil then
        local build = require("snowmoon.build_identity")
        if type(build.source_revision) == "string" and build.source_revision ~= ""
            and build.source_revision ~= "unrecorded" then
            revision = build.source_revision
        else
            revision = "unrecorded"
        end
    end
    assert(type(revision) == "string" and revision ~= "",
        "provenance engine_revision must be a nonempty string")

    local rank, world_size = options.rank, options.world_size
    if rank == nil and world_size == nil then
        rank, world_size = 0, 1
    else
        assert(rank ~= nil and world_size ~= nil,
            "provenance rank and world_size must be provided together")
        world_size = exact_integer(world_size, "provenance world_size", 1, modifier)
        rank = exact_integer(rank, "provenance rank", 0, world_size - 1)
    end

    local seed_values = options.seeds
    if seed_values == nil then seed_values = {} end
    assert(type(seed_values) == "table", "provenance seeds must be a table")
    local base = {}
    for name, seed in pairs(seed_values) do
        assert(type(name) == "string" and name ~= "",
            "provenance seed names must be nonempty strings")
        assert(type(seed) == "number" and seed == seed and seed < 2^53
            and seed >= 0 and seed == math.floor(seed),
            "provenance seed values must be nonnegative exact integers below 2^53: " .. name)
        base[name] = seed
    end
    local effective = {}
    if world_size > 1 then
        for name, seed in pairs(base) do
            assert(seed <= modifier - 1,
                "rank-aware provenance requires seeds <= " .. tostring(modifier - 1) .. ": " .. name)
            effective[name] = provenance.rank_seed(seed, rank, world_size, name)
        end
    else
        for name, seed in pairs(base) do effective[name] = seed end
    end

    local backend = options.backend
    if backend == nil then
        backend = { device = "unrecorded", precision = "unrecorded" }
    else
        assert(type(backend) == "table", "provenance backend must be a table")
        backend = json_copy(backend, "provenance backend")
        assert(type(backend.device) == "string" and backend.device ~= "",
            "provenance backend requires a nonempty device string")
        if backend.precision ~= nil then
            assert(type(backend.precision) == "string" and backend.precision ~= "",
                "provenance backend precision must be a nonempty string")
        end
    end
    local hardware = options.hardware
    if hardware == nil then hardware = {} else
        assert(type(hardware) == "table", "provenance hardware must be a table")
        hardware = json_copy(hardware, "provenance hardware")
    end

    local result = {
        schema = "snowmoon.diagnostics.provenance.v1",
        engine = object({ version = version, revision = revision }),
        config_hash = provenance.config_hash(config),
        config = config,
        dataset = dataset,
        seeds = object({
            base = object(base),
            effective = object(effective),
            rank = rank,
            world_size = world_size,
        }),
        backend = object(backend),
        hardware = object(hardware),
    }
    return json_copy(result, "provenance")
end

function provenance.preflight(options)
    assert(type(options) == "table", "preflight options must be a table")
    validate_keys(options, {
        config = true, dataset = true, seeds = true, rank = true, world_size = true,
        device = true, precision = true, steps = true, tokens_per_step = true,
        checkpoint_path = true, resume_from = true, engine_revision = true,
        backend = true, hardware = true, checkpoint_overwrite = true,
        publication_probe = true,
    }, "preflight option")
    local device = options.device
    assert(device == "cpu" or device == "cuda", "preflight device must be cpu or cuda")
    local precision = options.precision or "float32"
    assert(precision == "float32" or precision == "bfloat16" or precision == "bfloat16_activations"
        or precision == "float16", "preflight precision must be float32, bfloat16, bfloat16_activations, or float16")
    if precision ~= "float32" then
        assert(device == "cuda", "mixed precision preflight requires the CUDA device")
    end
    local steps = exact_integer(options.steps, "preflight steps", 1, 2^53 - 1)
    local tokens_per_step = exact_integer(options.tokens_per_step, "preflight tokens_per_step", 1, 2^53 - 1)
    local total_tokens = steps * tokens_per_step
    assert(total_tokens < 2^53 and total_tokens == math.floor(total_tokens),
        "preflight token count must remain an exact integer below 2^53")
    assert(type(options.seeds) == "table" and next(options.seeds) ~= nil,
        "preflight requires at least one seed")
    assert(options.checkpoint_overwrite == nil or type(options.checkpoint_overwrite) == "boolean",
        "preflight checkpoint_overwrite must be a boolean")
    assert(options.publication_probe == nil or type(options.publication_probe) == "boolean",
        "preflight publication_probe must be a boolean")
    local checkpoint = {}
    if options.checkpoint_path ~= nil then
        assert(type(options.checkpoint_path) == "string" and options.checkpoint_path ~= "",
            "preflight checkpoint_path must be a nonempty string")
        checkpoint.path = checkpoint_file.destination(options.checkpoint_path)
        checkpoint.provided_path = options.checkpoint_path
        local exists = not pcall(checkpoint_file.require_new, checkpoint.path)
        checkpoint.exists = exists
        if options.checkpoint_overwrite ~= nil then
            assert(options.checkpoint_overwrite or not exists,
                "preflight checkpoint_path already exists; set checkpoint_overwrite=true to replace")
        end
        if options.publication_probe == true then
            local probe_path = checkpoint.path .. ".preflight-publication-probe"
            local content = "snowmoon-preflight-publication-probe\n"
            local ok, problem = pcall(function()
                checkpoint_file.atomic_write(probe_path, function(file)
                    assert(file:write(content))
                end, false, true)
                local file = assert(io.open(probe_path, "rb"))
                local actual = file:read("*a")
                file:close()
                assert(actual == content, "preflight publication probe content mismatch")
            end)
            local removed = os.remove(probe_path)
            if not ok then error(problem, 0) end
            assert(removed, "preflight could not clean publication probe")
            checkpoint.publication_probe = object({
                published = true,
                content_verified = true,
                cleaned = true,
            })
        end
    elseif options.publication_probe == true then
        error("preflight publication_probe requires checkpoint_path", 0)
    end
    if options.resume_from ~= nil then
        assert(type(options.resume_from) == "string" and options.resume_from ~= "",
            "preflight resume_from must be a nonempty string")
        local file = io.open(options.resume_from, "rb")
        assert(file ~= nil, "preflight resume_from cannot open " .. options.resume_from)
        local size = file:seek("end")
        file:close()
        assert(size ~= nil and size > 0, "preflight resume_from is empty: " .. options.resume_from)
        checkpoint.resume_from = options.resume_from
        checkpoint.resume_bytes = size
    end
    local backend = options.backend
    if backend == nil then backend = { device = device, precision = precision } end
    local prov = provenance.provenance({
        engine_revision = options.engine_revision,
        config = options.config,
        dataset = options.dataset,
        seeds = options.seeds,
        rank = options.rank,
        world_size = options.world_size,
        backend = backend,
        hardware = options.hardware,
    })
    local health = provenance.health(device)
    assert(health.available, "preflight device is unavailable: " .. tostring(health.reason))
    local result = {
        schema = "snowmoon.diagnostics.preflight.v1",
        passed = true,
        total_tokens = total_tokens,
        provenance = prov,
        checkpoint = object(checkpoint),
        health = health,
    }
    return json_copy(result, "preflight")
end

return provenance
