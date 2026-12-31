-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")

local function near(actual, expected, tolerance, label)
    assert(math.abs(actual - expected) <= (tolerance or 1e-12),
        ("%s expected %.12g got %.12g"):format(label, expected, actual))
end

-- Deterministic config hashing is canonical over key order and sensitive to values.
local config = { model = { width = 16, heads = 4 }, steps = 8, lr = 0.01 }
local hash_a = sm.diagnostics.config_hash({ steps = 8, lr = 0.01, model = { heads = 4, width = 16 } })
local hash_b = sm.diagnostics.config_hash(config)
assert(hash_a == hash_b and hash_b:find("^snowmoon%-config%-v1:") ~= nil)
assert(sm.diagnostics.config_hash({ model = { width = 16, heads = 4 }, steps = 9, lr = 0.01 }) ~= hash_b)
assert(sm.diagnostics.config_hash({ model = { width = 16, heads = 5 }, steps = 8, lr = 0.01 }) ~= hash_b)
assert(sm.diagnostics.config_hash({ 1, 2 }) ~= sm.diagnostics.config_hash({ 2, 1 }))
assert(sm.diagnostics.config_hash({}) == sm.diagnostics.config_hash({}))
check.fails("config_hash expects a config table", function() sm.diagnostics.config_hash(nil) end)
check.fails("unsupported JSON value type", function()
    sm.diagnostics.config_hash({ callback = function() end })
end)

-- Rank-aware seeds are deterministic, distinct, and bounded for PRNG use.
local base_seed = 9137
local seed_a = sm.diagnostics.rank_seed(base_seed, 0, 4, "data")
local seed_b = sm.diagnostics.rank_seed(base_seed, 1, 4, "data")
local seed_c = sm.diagnostics.rank_seed(base_seed, 1, 4, "validation")
assert(seed_a == sm.diagnostics.rank_seed(base_seed, 0, 4, "data"))
assert(seed_a ~= seed_b and seed_b ~= seed_c and seed_a ~= seed_c)
for _, seed in ipairs({ seed_a, seed_b, seed_c }) do
    assert(seed >= 0 and seed <= 2147483646 and seed % 1 == 0)
end
assert(sm.diagnostics.rank_seed(0, 0, 1, 0) == sm.diagnostics.rank_seed(0, 0, 1, 0))
check.fails("rank_seed seed must be an exact integer in range", function()
    sm.diagnostics.rank_seed(-1, 0, 1, "data")
end)
check.fails("rank_seed seed must be an exact integer in range", function()
    sm.diagnostics.rank_seed(2147483647, 0, 1, "data")
end)
check.fails("rank_seed rank must be an exact integer in range", function()
    sm.diagnostics.rank_seed(1, 2, 2, "data")
end)
check.fails("rank_seed world_size must be an exact integer in range", function()
    sm.diagnostics.rank_seed(1, 0, 0, "data")
end)
check.fails("rank_seed stream must be a nonempty string", function()
    sm.diagnostics.rank_seed(1, 0, 1, "")
end)

-- Provenance pins engine/config/dataset/seeds/backend/hardware and validates JSON.
local dataset = { identity = "diagnostics-fixture-v1", tokens = 128, splits = { train = 100, validation = 28 } }
local seeds = { model = 1729, data = 9137, validation = 1433 }
local provenance = sm.diagnostics.provenance({
    engine_revision = "test-rev",
    config = config,
    dataset = dataset,
    seeds = seeds,
    rank = 0,
    world_size = 1,
    backend = { device = "cpu", precision = "float32" },
    hardware = { os = "fixture-os" },
})
assert(provenance.schema == "snowmoon.diagnostics.provenance.v1")
assert(provenance.engine.version == "0.1.1-1" and provenance.engine.revision == "test-rev")
assert(provenance.config_hash == hash_b and provenance.config.steps == 8)
assert(provenance.dataset.identity == "diagnostics-fixture-v1" and provenance.dataset.tokens == 128)
assert(provenance.seeds.base.data == 9137 and provenance.seeds.effective.data == 9137)
assert(provenance.seeds.rank == 0 and provenance.seeds.world_size == 1)
assert(provenance.backend.device == "cpu" and provenance.backend.precision == "float32")
assert(provenance.hardware.os == "fixture-os")
local encoded = sm.json.encode(provenance)
local decoded = sm.json.decode(encoded)
assert(decoded.config_hash == hash_b and decoded.engine.revision == "test-rev"
    and decoded.seeds.base.validation == 1433)
local default_revision = sm.diagnostics.provenance({ config = {}, dataset = { identity = "d" } })
assert(type(default_revision.engine.revision) == "string" and default_revision.engine.revision ~= "")
assert(next(default_revision.backend) ~= nil and default_revision.backend.device == "unrecorded")
local ranked = sm.diagnostics.provenance({
    config = config, dataset = dataset, seeds = seeds, rank = 2, world_size = 4,
})
assert(ranked.seeds.rank == 2 and ranked.seeds.world_size == 4)
for name, seed in pairs(seeds) do
    assert(ranked.seeds.base[name] == seed)
    assert(ranked.seeds.effective[name] == sm.diagnostics.rank_seed(seed, 2, 4, name))
    assert(ranked.seeds.effective[name] ~= seed)
end
local ranked_json = sm.json.decode(sm.json.encode(ranked))
assert(ranked_json.seeds.effective.model == ranked.seeds.effective.model)
check.fails("provenance requires a config table", function()
    sm.diagnostics.provenance({ dataset = dataset })
end)
check.fails("provenance dataset requires a nonempty identity string", function()
    sm.diagnostics.provenance({ config = config, dataset = { identity = "" } })
end)
check.fails("provenance rank and world_size must be provided together", function()
    sm.diagnostics.provenance({ config = config, dataset = dataset, rank = 0 })
end)
check.fails("provenance rank must be an exact integer in range", function()
    sm.diagnostics.provenance({ config = config, dataset = dataset, rank = 4, world_size = 4 })
end)
check.fails("rank-aware provenance requires seeds <= 2147483646: data", function()
    sm.diagnostics.provenance({ config = config, dataset = dataset, seeds = { data = 2147483647 },
        rank = 1, world_size = 2 })
end)
check.fails("provenance backend requires a nonempty device string", function()
    sm.diagnostics.provenance({ config = config, dataset = dataset, backend = {} })
end)
check.fails("provenance hardware must be JSON-serializable", function()
    sm.diagnostics.provenance({ config = config, dataset = dataset, hardware = { fn = function() end } })
end)
check.fails("unknown provenance option field", function()
    sm.diagnostics.provenance({ config = config, dataset = dataset, extra = true })
end)

-- 6ND FLOP estimates and explicit MFU denominators.
local flops = sm.diagnostics.training_flops({
    parameters = 1000, tokens = 250, parameter_definition = "total-trainable",
})
assert(flops.estimator == "6ND" and flops.factor == 6 and flops.parameters == 1000
    and flops.tokens == 250 and flops.flops == 1500000
    and flops.parameter_definition == "total-trainable")
assert(sm.diagnostics.training_flops({ parameters = 1000, tokens = 0 }).flops == 0)
check.fails("training_flops parameters must be an exact integer", function()
    sm.diagnostics.training_flops({ parameters = 0, tokens = 10 })
end)
check.fails("training_flops tokens must be an exact integer", function()
    sm.diagnostics.training_flops({ parameters = 1, tokens = 1.5 })
end)
check.fails("training_flops parameter_definition must be a nonempty string", function()
    sm.diagnostics.training_flops({ parameters = 1, tokens = 1, parameter_definition = "" })
end)
check.fails("unknown training_flops option field", function()
    sm.diagnostics.training_flops({ parameters = 1, tokens = 1, extra = true })
end)

local efficiency = sm.diagnostics.training_efficiency({
    parameters = 1000, tokens = 250, seconds = 0.5,
    parameter_definition = "total-trainable",
    theoretical_peak_tflops = 100, theoretical_source = "spec-sheet",
    kernel_ceiling_tflops = 20, kernel_source = "measured-gemm",
})
local achieved = 1500000 / 0.5 / 1e12
near(efficiency.flops, 1500000, 0, "efficiency flops")
near(efficiency.achieved_tflops, achieved, 0, "achieved tflops")
near(efficiency.tokens_per_sec, 500, 0, "tokens/sec")
assert(efficiency.mfu.theoretical.available == true
    and efficiency.mfu.theoretical.tflops == 100
    and efficiency.mfu.theoretical.source == "spec-sheet")
near(efficiency.mfu.theoretical.mfu_percent, 100 * achieved / 100, 1e-12, "theoretical mfu")
assert(efficiency.mfu.kernel_ceiling.available == true
    and efficiency.mfu.kernel_ceiling.tflops == 20
    and efficiency.mfu.kernel_ceiling.source == "measured-gemm")
near(efficiency.mfu.kernel_ceiling.mfu_percent, 100 * achieved / 20, 1e-12, "kernel mfu")
local no_denominators = sm.diagnostics.training_efficiency({ parameters = 1000, tokens = 250, seconds = 0.5 })
assert(no_denominators.mfu.theoretical.available == false
    and no_denominators.mfu.theoretical.reason == "not-provided"
    and no_denominators.mfu.kernel_ceiling.available == false
    and no_denominators.mfu.kernel_ceiling.reason == "not-provided")
local default_source = sm.diagnostics.training_efficiency({
    parameters = 100, tokens = 10, seconds = 1, kernel_ceiling_tflops = 1,
})
assert(default_source.mfu.kernel_ceiling.source == "caller-provided")
check.fails("training_efficiency seconds must be positive", function()
    sm.diagnostics.training_efficiency({ parameters = 10, tokens = 10, seconds = 0 })
end)
check.fails("theoretical_peak_tflops must be positive", function()
    sm.diagnostics.training_efficiency({ parameters = 10, tokens = 10, seconds = 1,
        theoretical_peak_tflops = 0 })
end)
check.fails("theoretical_peak_source requires theoretical_peak_tflops", function()
    sm.diagnostics.training_efficiency({ parameters = 10, tokens = 10, seconds = 1,
        theoretical_source = "spec" })
end)
check.fails("kernel_ceiling_source requires kernel_ceiling_tflops", function()
    sm.diagnostics.training_efficiency({ parameters = 10, tokens = 10, seconds = 1,
        kernel_source = "measured" })
end)
check.fails("kernel_ceiling_tflops must be a finite number", function()
    sm.diagnostics.training_efficiency({ parameters = 10, tokens = 10, seconds = 1,
        kernel_ceiling_tflops = 0 / 0 })
end)
check.fails("unknown training_efficiency option field", function()
    sm.diagnostics.training_efficiency({ parameters = 10, tokens = 10, seconds = 1, extra = true })
end)

-- Preflight validates budget, precision/device, checkpoint path, and resume input.
local tmp = os.tmpname()
os.remove(tmp)
local resume_file = assert(io.open(tmp, "wb"))
resume_file:write("SNOWMOON synthetic checkpoint preflight fixture\n")
resume_file:close()
local planned = sm.diagnostics.preflight({
    engine_revision = "preflight-rev",
    config = config,
    dataset = dataset,
    seeds = seeds,
    rank = 0,
    world_size = 1,
    device = "cpu",
    precision = "float32",
    steps = 8,
    tokens_per_step = 24,
    checkpoint_path = tmp .. ".out",
    resume_from = tmp,
})
assert(planned.schema == "snowmoon.diagnostics.preflight.v1" and planned.passed == true)
assert(planned.total_tokens == 192)
assert(planned.provenance.config_hash == hash_b and planned.provenance.engine.revision == "preflight-rev")
assert(planned.provenance.backend.device == "cpu" and planned.provenance.backend.precision == "float32")
assert(planned.checkpoint.provided_path == tmp .. ".out")
assert(planned.checkpoint.resume_from == tmp and planned.checkpoint.resume_bytes > 0)
local planned_plain = sm.diagnostics.preflight({
    config = config, dataset = dataset, seeds = seeds, device = "cpu", precision = "float32",
    steps = 2, tokens_per_step = 3,
})
assert(planned_plain.total_tokens == 6 and next(planned_plain.checkpoint) == nil)
check.fails("mixed precision preflight requires the CUDA device", function()
    sm.diagnostics.preflight({ config = config, dataset = dataset, seeds = seeds, device = "cpu",
        precision = "bfloat16", steps = 1, tokens_per_step = 1 })
end)
check.fails("preflight precision must be", function()
    sm.diagnostics.preflight({ config = config, dataset = dataset, seeds = seeds, device = "cpu",
        precision = "int8", steps = 1, tokens_per_step = 1 })
end)
check.fails("preflight device must be cpu or cuda", function()
    sm.diagnostics.preflight({ config = config, dataset = dataset, seeds = seeds, device = "metal",
        precision = "float32", steps = 1, tokens_per_step = 1 })
end)
check.fails("preflight steps must be an exact integer", function()
    sm.diagnostics.preflight({ config = config, dataset = dataset, seeds = seeds, device = "cpu",
        steps = 0, tokens_per_step = 1 })
end)
check.fails("preflight requires at least one seed", function()
    sm.diagnostics.preflight({ config = config, dataset = dataset, seeds = {}, device = "cpu",
        steps = 1, tokens_per_step = 1 })
end)
check.fails("cannot resolve path", function()
    sm.diagnostics.preflight({ config = config, dataset = dataset, seeds = seeds, device = "cpu",
        steps = 1, tokens_per_step = 1, checkpoint_path = "/no/such/directory/checkpoint.chk" })
end)
check.fails("preflight resume_from cannot open", function()
    sm.diagnostics.preflight({ config = config, dataset = dataset, seeds = seeds, device = "cpu",
        steps = 1, tokens_per_step = 1, resume_from = tmp .. ".missing" })
end)
local empty_file = assert(io.open(tmp .. ".empty", "wb"))
empty_file:close()
check.fails("preflight resume_from is empty", function()
    sm.diagnostics.preflight({ config = config, dataset = dataset, seeds = seeds, device = "cpu",
        steps = 1, tokens_per_step = 1, resume_from = tmp .. ".empty" })
end)
check.fails("unknown preflight option field", function()
    sm.diagnostics.preflight({ config = config, dataset = dataset, seeds = seeds, device = "cpu",
        steps = 1, tokens_per_step = 1, extra = true })
end)
os.remove(tmp)
os.remove(tmp .. ".empty")

-- Hardware and memory reporting match the named backend without inventing peaks.
local hardware_cpu = sm.diagnostics.hardware("cpu", { cpu_model = "Fixture CPU" })
assert(hardware_cpu.device == "cpu" and hardware_cpu.cpu_model == "Fixture CPU")
assert(hardware_cpu.luajit == jit.version and hardware_cpu.os == jit.os and hardware_cpu.arch == jit.arch)
assert(type(sm.diagnostics.hardware("cpu").cpu_model) == "string"
    and sm.diagnostics.hardware("cpu").cpu_model ~= "")
check.fails("hardware cpu_model must be a nonempty string", function()
    sm.diagnostics.hardware("cpu", { cpu_model = "" })
end)
check.fails("unknown hardware options field", function()
    sm.diagnostics.hardware("cpu", { extra = true })
end)
check.fails("hardware device must be cpu or cuda", function()
    sm.diagnostics.hardware("metal")
end)
local memory_cpu = sm.diagnostics.memory("cpu")
assert(memory_cpu.device == "cpu" and memory_cpu.backend == "lua-heap"
    and memory_cpu.peak_available == false and memory_cpu.lua_heap_kb >= 0)
near(memory_cpu.current_lua_heap_bytes, memory_cpu.lua_heap_kb * 1024, 1e-6, "cpu heap bytes")
assert(sm.json.decode(sm.json.encode(memory_cpu)).backend == "lua-heap")
do
    local held = sm.zeros({ 2048 }, { dtype = "float32" })
    local active = sm.diagnostics.memory("cpu")
    assert(active.tensor_allocated_bytes >= 8192)
    assert(active.tensor_peak_allocated_bytes >= active.tensor_allocated_bytes)
    sm.memory.reset_peak("cpu")
    local reset = sm.diagnostics.memory("cpu")
    assert(reset.tensor_peak_allocated_bytes == reset.tensor_allocated_bytes)
    assert(held:numel() == 2048)
    check.fails("expects cuda or cpu", function() sm.memory.reset_peak("metal") end)
    local stats = sm.memory.stats("cpu")
    assert(stats.backend == "cpu" and stats.allocated_bytes >= 8192
        and stats.peak_allocated_bytes >= stats.allocated_bytes
        and stats.allocations >= stats.live_allocations and stats.frees >= 0)
    local snapshot = sm.memory.snapshot("cpu")
    assert(snapshot.backend == "cpu" and snapshot.pool.backend == "cpu"
        and snapshot.pool.allocated_bytes == stats.allocated_bytes
        and snapshot.device.available == false and type(snapshot.bins) == "table")
    check.fails("memory.stats expects cuda or cpu", function() sm.memory.stats("metal") end)
    check.fails("memory.snapshot expects cuda or cpu", function() sm.memory.snapshot("metal") end)
end
assert(memory_cpu.tensor_peak_available == true and memory_cpu.tensor_allocated_bytes >= 0
    and memory_cpu.tensor_peak_allocated_bytes >= memory_cpu.tensor_allocated_bytes
    and memory_cpu.tensor_allocations >= memory_cpu.tensor_live_allocations
    and memory_cpu.tensor_frees >= 0)
do
    local before = sm.diagnostics.memory("cpu")
    local live
    sm.memory.scope(function()
        local scratch = sm.zeros({ 1024 }, { dtype = "float32" })
        live = sm.diagnostics.memory("cpu")
        assert(scratch:numel() == 1024)
    end)
    assert(live.tensor_allocated_bytes >= before.tensor_allocated_bytes + 4096)
    assert(live.tensor_peak_allocated_bytes >= live.tensor_allocated_bytes)
    assert(live.tensor_allocations >= before.tensor_allocations + 1)
end
check.fails("memory device must be cpu or cuda", function()
    sm.diagnostics.memory("metal")
end)
if device == "cuda" then
    local scratch = sm.zeros({ 64 }, { device = "cuda", dtype = "float32" })
    local memory_cuda = sm.diagnostics.memory("cuda")
    assert(memory_cuda.device == "cuda" and memory_cuda.backend == "snowmoon-cuda-allocator"
        and memory_cuda.peak_available == true)
    assert(memory_cuda.peak_allocated_bytes >= memory_cuda.allocated_bytes
        and memory_cuda.peak_reserved_bytes >= memory_cuda.reserved_bytes
        and memory_cuda.device_total_bytes > 0 and memory_cuda.device_allocations >= 1)
    assert(sm.json.decode(sm.json.encode(memory_cuda)).device == "cuda")
    local hardware_cuda = sm.diagnostics.hardware("cuda")
    assert(hardware_cuda.device == "cuda" and type(hardware_cuda.gpu) == "string"
        and hardware_cuda.gpu ~= "" and hardware_cuda.capability:match("^%d+%.%d+$") ~= nil
        and type(hardware_cuda.driver) == "string" and hardware_cuda.driver ~= ""
        and type(hardware_cuda.runtime) == "string" and hardware_cuda.runtime ~= ""
        and type(hardware_cuda.nvrtc) == "string" and hardware_cuda.nvrtc ~= "")
    check.fails("hardware cpu_model is only valid for the CPU device", function()
        sm.diagnostics.hardware("cuda", { cpu_model = "Fixture CPU" })
    end)
    assert(scratch:numel() == 64)
end

do
    local build = require("snowmoon.build_identity")
    assert(build.format == 1 and type(build.id) == "string" and build.id ~= "")
    assert(type(build.source_revision) == "string" and build.source_revision ~= "")
    assert(type(build.source_checksum) == "string" and build.source_checksum ~= "")
    assert(type(build.luajit_revision) == "string" and build.luajit_revision ~= "")
    assert(type(build.package_version) == "string" and build.package_version ~= "")
    assert(type(build.platform) == "string" and build.platform ~= "")
    assert(type(build.docs_revision) == "string" and build.docs_revision ~= "")
end

print(("PASS %s diagnostics config hashes, rank seeds, provenance, 6ND FLOPs/MFU, preflight, hardware, and memory reporting"):format(device))
