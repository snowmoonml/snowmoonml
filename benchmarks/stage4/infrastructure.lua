-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Stage 4 PB6 infrastructure evidence hardening: preflight publication probe,
-- checkpoint publication/resume atomicity, temporary storage/data throughput,
-- stream/allocator latency, GPU health reporting, CUDA stream latency, and
-- CUDA graph vs eager launch overhead.
-- Usage: luajit benchmarks/stage4/infrastructure.lua [cpu|cuda]

local sm = require("snowmoon")
local now = require("benchmarks.clock")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")

local function synchronize()
    if device == "cuda" then sm.cuda.synchronize() end
end

local function median(values)
    local copy = {}
    for index, value in ipairs(values) do copy[index] = value end
    table.sort(copy)
    return copy[math.floor((#copy + 1) / 2)]
end

local function measure(fn, warmups, samples)
    for _ = 1, warmups do fn() end
    synchronize()
    local times = {}
    for sample = 1, samples do
        synchronize()
        local started = now()
        fn()
        synchronize()
        local elapsed = now() - started
        assert(elapsed >= 1e-9 and elapsed < math.huge, "infrastructure probe timing is invalid")
        times[sample] = elapsed
    end
    return median(times), math.min(unpack(times)), math.max(unpack(times))
end

local function file_size(path)
    local file = assert(io.open(path, "rb"))
    local size = file:seek("end")
    file:close()
    return size
end

local function values(value)
    local raw = value:to("cpu"):to_table({ flat = true })
    local result = {}
    for index = 1, #raw do result[index] = tonumber(raw[index]) end
    return result
end

local function max_abs_diff(left, right)
    assert(#left == #right, "tensor sizes differ")
    local maximum = 0
    for index = 1, #left do
        local difference = math.abs(left[index] - right[index])
        if difference > maximum then maximum = difference end
    end
    return maximum
end

local directory = os.tmpname()
os.remove(directory)
assert(os.execute("mkdir -p '" .. directory .. "'"))

-- Health and provenance evidence for the named backend.
local health = sm.diagnostics.health(device)
assert(health.available == true and health.status == "ok", "device health check failed: " .. tostring(health.reason))
assert(health.schema == "snowmoon.diagnostics.health.v1")
print("STAGE4 infrastructure_health_json " .. sm.json.encode(health))
local hardware = sm.diagnostics.hardware(device)
local provenance = sm.diagnostics.provenance({
    engine_revision = os.getenv("SNOWMOON_ENGINE_REVISION"),
    config = { probe = "stage4-infrastructure-v1", payload_bytes = 8 * 1024 * 1024, jsonl_records = 16384 },
    dataset = { identity = "stage4-synthetic-infrastructure-v1" },
    backend = { device = device, precision = "float32",
        tf32_override = os.getenv("NVIDIA_TF32_OVERRIDE") or "unset",
        openblas_threads = os.getenv("OPENBLAS_NUM_THREADS") or "unset",
        omp_threads = os.getenv("OMP_NUM_THREADS") or "unset" },
    hardware = hardware,
})
print("STAGE4 infrastructure_provenance_json " .. sm.json.encode(provenance))

-- Preflight publication probe (opt-in writes and removes a sibling probe).
local planned_checkpoint = directory .. "/planned.chk"
local planned = sm.diagnostics.preflight({
    engine_revision = provenance.engine.revision,
    config = { probe = "stage4-infrastructure-preflight-v1" },
    dataset = { identity = "stage4-synthetic-infrastructure-v1" },
    seeds = { data = 9137 },
    device = device,
    precision = "float32",
    steps = 4,
    tokens_per_step = 24,
    checkpoint_path = planned_checkpoint,
    checkpoint_overwrite = false,
    publication_probe = true,
    backend = { device = device, precision = "float32" },
    hardware = hardware,
})
assert(planned.passed == true and planned.health.available == true)
assert(planned.checkpoint.publication_probe.published == true
    and planned.checkpoint.publication_probe.content_verified == true
    and planned.checkpoint.publication_probe.cleaned == true)
assert(io.open(planned_checkpoint, "rb") == nil)
assert(io.open(planned_checkpoint .. ".preflight-publication-probe", "rb") == nil)

-- Checkpoint publication no-clobber, failed overwrite preservation, and
-- atomic resume rollback across components.
local publication_path = directory .. "/publication.chk"
local save_a = sm.tensor({ 1, 2, 3 }, { 3 })
local save_b = sm.tensor({ 4, 5 }, { 2 })
sm.checkpoint.save(publication_path, { a = save_a, b = save_b })
local clobber_failed = not pcall(function()
    sm.checkpoint.save(publication_path, { a = save_a, b = save_b })
end)
assert(clobber_failed, "checkpoint publication clobbered an existing file")
local bad_component = {
    state_dict = function() return { bad = function() end } end,
    prepare_load_state_dict = function() return function() end end,
}
local bad_overwrite_failed = not pcall(function()
    sm.checkpoint.save(publication_path, { bad = bad_component }, { overwrite = true })
end)
assert(bad_overwrite_failed, "invalid checkpoint overwrite unexpectedly succeeded")
local preserved_a, preserved_b = sm.zeros({ 3 }), sm.zeros({ 2 })
sm.checkpoint.load(publication_path, { a = preserved_a, b = preserved_b })
assert(max_abs_diff(values(preserved_a), { 1, 2, 3 }) == 0
    and max_abs_diff(values(preserved_b), { 4, 5 }) == 0)
local scan = io.popen("find '" .. directory .. "' -maxdepth 1 -type f -name '*.partial.*'")
local partials = scan:read("*a")
assert(scan:close() and partials == "", "failed publication left partial files")

local resume_dest_a = sm.zeros({ 3 })
local resume_wrong_b = sm.zeros({ 3 })
local resume_failed = not pcall(function()
    sm.checkpoint.load(publication_path, { a = resume_dest_a, b = resume_wrong_b })
end)
assert(resume_failed and resume_dest_a:get(1) == 0 and resume_dest_a:get(2) == 0
    and resume_dest_a:get(3) == 0, "failed checkpoint load mutated an earlier component")
local resumed_a, resumed_b = sm.zeros({ 3 }), sm.zeros({ 2 })
sm.checkpoint.load(publication_path, { a = resumed_a, b = resumed_b })
assert(max_abs_diff(values(resumed_a), { 1, 2, 3 }) == 0
    and max_abs_diff(values(resumed_b), { 4, 5 }) == 0)
os.remove(publication_path)

-- Temporary-file tensor storage throughput (atomic Safetensors publication).
local payload_bytes = 8 * 1024 * 1024
local storage_path = directory .. "/payload.safetensors"
local payload = sm.ones({ 2048, 1024 }, { device = "cpu", dtype = "float32" })
local write_started = now()
sm.checkpoint.write_tensors(storage_path, { payload = payload })
local storage_write_ms = now() - write_started
local stored_bytes = file_size(storage_path)
assert(stored_bytes >= payload_bytes)
local read_started = now()
local loaded_payload = sm.checkpoint.read_tensor(storage_path, "payload")
local storage_read_ms = now() - read_started
assert(loaded_payload:shape()[1] == 2048 and loaded_payload:shape()[2] == 1024
    and loaded_payload:get(2048, 1024) == 1)
local storage_write_mb_s = payload_bytes / (storage_write_ms / 1000) / 1e6
local storage_read_mb_s = payload_bytes / (storage_read_ms / 1000) / 1e6
os.remove(storage_path)

-- JSONL file scan/parse throughput on a deterministic temporary file.
local jsonl_path = directory .. "/records.jsonl"
local record_count = 16384
local text = string.rep("abcdefghij", 12)
do
    local file = assert(io.open(jsonl_path, "wb"))
    for id = 1, record_count do
        assert(file:write(('{"id":%d,"text":"%s","values":[%d,%d,%d,%d]}\n')
            :format(id, text, id % 97, (id * 3) % 89, (id * 7) % 83, (id * 11) % 79)))
    end
    file:close()
end
local jsonl_bytes = file_size(jsonl_path)
local jsonl_started = now()
local source = sm.data.jsonl(jsonl_path, { skip_blank = true, fingerprint = "stage4-infrastructure-jsonl-v1" })
local cursor = source:initial_cursor()
local parsed_records = 0
while true do
    local record, next_cursor = source:read(cursor)
    if record == nil then break end
    parsed_records = parsed_records + 1
    assert(record.id == parsed_records)
    cursor = next_cursor
end
source:close()
local jsonl_ms = now() - jsonl_started
assert(parsed_records == record_count)
local jsonl_scan_mb_s = jsonl_bytes / (jsonl_ms / 1000) / 1e6
local jsonl_records_s = record_count / (jsonl_ms / 1000)
os.remove(jsonl_path)

-- Stream iteration and checkpoint-restore latency.
local stream_count, stream_batch = 64000, 64
local stream = sm.data.stream(sm.data.range(1, stream_count + 1), { batch_size = stream_batch })
local stream_started = now()
local batches = 0
while stream() do batches = batches + 1 end
local stream_ms = now() - stream_started
assert(batches == stream_count / stream_batch)
local stream_batch_us = stream_ms * 1000 / batches
local restore_source = sm.data.stream(sm.data.range(1, stream_count + 1), { batch_size = stream_batch })
restore_source()
local saved_state = restore_source:state_dict()
local restored = sm.data.stream(sm.data.range(1, stream_count + 1), { batch_size = stream_batch })
for _ = 1, 20 do restored:load_state_dict(saved_state) end
local restore_started = now()
for _ = 1, 100 do restored:load_state_dict(saved_state) end
local restore_ms = now() - restore_started
assert(restored:state_dict().position == saved_state.position)
local stream_restore_us = restore_ms * 1000 / 100

-- Small tensor allocation latency and post-GC live-byte accounting.
local function small_alloc()
    local value = sm.zeros({ 256 }, { device = device, dtype = "float32" })
    return value:numel()
end
for _ = 1, 20 do small_alloc() end
collectgarbage("collect")
collectgarbage("collect")
local live_before = device == "cuda" and sm.memory.stats().allocated_bytes or nil
synchronize()
local alloc_started = now()
for _ = 1, 500 do small_alloc() end
synchronize()
local alloc_ms = now() - alloc_started
collectgarbage("collect")
collectgarbage("collect")
local live_after = device == "cuda" and sm.memory.stats().allocated_bytes or nil
local allocator_delta = device == "cuda" and (live_after - live_before) or 0
assert(device ~= "cuda" or allocator_delta == 0, "small tensor allocations leaked live CUDA bytes")
local zero_alloc_us = alloc_ms * 1000 / 500
print("STAGE4 infrastructure_memory_json " .. sm.json.encode(sm.diagnostics.memory(device)))

-- CUDA stream and graph launch overhead checks.
local cuda_stream_create_us, cuda_stream_sync_us
local graph_nodes, graph_parity_error, graph_eager_us, graph_launch_us, graph_speedup
if device == "cuda" then
    cuda_stream_create_us = measure(function()
        local stream = sm.cuda.Stream()
        stream:close()
    end, 2, 20) * 1000
    local probe_stream = sm.cuda.Stream()
    cuda_stream_sync_us = measure(function() probe_stream:synchronize() end, 2, 20) * 1000
    probe_stream:close()

    local graph_input = sm.ones({ 512 }, { device = "cuda", dtype = "float32" })
    local function region(value)
        return ((value + 1) * 2 - 1):abs()
    end
    local graph = sm.cuda.graph(region, { graph_input })
    graph_nodes = graph:node_count()
    local graph_output = sm.zeros({ 512 }, { device = "cuda", dtype = "float32" })
    local expected = region(graph_input)
    graph:replay_into({ graph_output }, graph_input)
    graph_parity_error = max_abs_diff(values(graph_output), values(expected))
    assert(graph_parity_error <= 1e-5, "CUDA graph parity failed: " .. graph_parity_error)
    local iterations = 500
    for _ = 1, 50 do graph:replay_into({ graph_output }, graph_input) end
    synchronize()
    local started = now()
    for _ = 1, iterations do graph:replay_into({ graph_output }, graph_input) end
    synchronize()
    graph_launch_us = (now() - started) * 1000 / iterations
    for _ = 1, 50 do local value = region(graph_input) end
    synchronize()
    started = now()
    for _ = 1, iterations do local value = region(graph_input) end
    synchronize()
    graph_eager_us = (now() - started) * 1000 / iterations
    graph_speedup = graph_eager_us / graph_launch_us
    graph:close()
else
    graph_parity_error = 0
end

assert(os.execute("rm -rf '" .. directory .. "'"))
local tolerance = 1e-5
local fields = {
    "passed=true",
    "device=" .. device,
    "health_status=" .. health.status,
    "preflight_probe_passed=true",
    "health_passed=true",
    "checkpoint_publication_passed=true",
    "resume_atomicity_passed=true",
    "data_throughput_passed=true",
    "storage_throughput_passed=true",
    "stream_latency_passed=true",
    "allocator_latency_passed=true",
    ("storage_payload_bytes=%d"):format(payload_bytes),
    ("storage_file_bytes=%d"):format(stored_bytes),
    ("storage_write_mb_per_sec=%.6f"):format(storage_write_mb_s),
    ("storage_read_mb_per_sec=%.6f"):format(storage_read_mb_s),
    ("jsonl_records=%d"):format(record_count),
    ("jsonl_bytes=%d"):format(jsonl_bytes),
    ("jsonl_scan_mb_per_sec=%.6f"):format(jsonl_scan_mb_s),
    ("jsonl_records_per_sec=%.6f"):format(jsonl_records_s),
    ("stream_batches=%d"):format(batches),
    ("stream_batch_us=%.6f"):format(stream_batch_us),
    ("stream_restore_us=%.6f"):format(stream_restore_us),
    ("zero_alloc_us=%.6f"):format(zero_alloc_us),
    ("allocator_live_delta_bytes=%d"):format(allocator_delta),
    ("graph_parity_error=%.9g"):format(graph_parity_error),
    ("tolerance=%g"):format(tolerance),
}
if device == "cuda" then
    fields[#fields + 1] = "cuda_stream_passed=true"
    fields[#fields + 1] = "cuda_graph_passed=true"
    fields[#fields + 1] = ("cuda_stream_create_us=%.6f"):format(cuda_stream_create_us)
    fields[#fields + 1] = ("cuda_stream_sync_us=%.6f"):format(cuda_stream_sync_us)
    fields[#fields + 1] = ("cuda_graph_nodes=%d"):format(graph_nodes)
    fields[#fields + 1] = ("cuda_graph_launch_us=%.6f"):format(graph_launch_us)
    fields[#fields + 1] = ("cuda_graph_eager_us=%.6f"):format(graph_eager_us)
    fields[#fields + 1] = ("cuda_graph_speedup=%.6f"):format(graph_speedup)
else
    fields[#fields + 1] = "cuda_stream_probe=skipped"
    fields[#fields + 1] = "cuda_graph_probe=skipped"
end
print("STAGE4 infrastructure_result " .. table.concat(fields, " "))
