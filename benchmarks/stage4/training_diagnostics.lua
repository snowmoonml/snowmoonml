-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Stage 4 PB2 training diagnostics workload: end-to-end tokens/sec, 6ND
-- FLOPs/MFU with explicit denominators, peak memory, checkpoint/eval timing,
-- preflight/resume parity, pinned provenance, raw metric rows, and
-- CPU/CUDA bandwidth/roofline/overhead probes.
-- Usage: luajit benchmarks/stage4/training_diagnostics.lua [cpu|cuda] [theoretical-tflops]

local sm = require("snowmoon")
local llama = require("examples.llama.llama_model")
local now = require("benchmarks.clock")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")
local theoretical_tflops = nil
if arg[2] ~= nil then
    theoretical_tflops = tonumber(arg[2])
    assert(theoretical_tflops and theoretical_tflops > 0 and theoretical_tflops < math.huge,
        "theoretical-tflops must be a positive finite number")
end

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
        assert(elapsed >= 0 and elapsed < math.huge, "benchmark probe timing is invalid")
        times[sample] = elapsed
    end
    return median(times), math.min(unpack(times)), math.max(unpack(times))
end

local function make_batch(seed, vocabulary, batch, time)
    local offset = seed % vocabulary
    local inputs, targets = {}, {}
    for row = 1, batch do
        for column = 1, time do
            local token = ((row * 3 + column * 5 + offset) % vocabulary) + 1
            inputs[#inputs + 1] = token
            targets[#targets + 1] = (token % vocabulary) + 1
        end
    end
    local options = { device = device, dtype = "int64" }
    return sm.tensor(inputs, { batch, time }, options), sm.tensor(targets, { batch, time }, options)
end

local vocabulary, width, heads, kv_heads, head_dim = 16, 16, 4, 2, 4
local intermediate, context, depth = 32, 8, 2
local batch, time = 4, 6
local steps, resume_at = 24, 12
local lr, weight_decay = 0.05, 0.01
local seeds = { model = 1729, data = 9137, validation = 1433 }

local raw_model_config = {
    model_type = "llama", vocab_size = vocabulary, hidden_size = width,
    num_attention_heads = heads, num_key_value_heads = kv_heads, head_dim = head_dim,
    intermediate_size = intermediate, num_hidden_layers = depth,
    max_position_embeddings = context, context = context, rms_norm_eps = 1e-5,
    rope_theta = 10000, tie_word_embeddings = true, seed = seeds.model,
}
local model_config = llama.config_from_hf(raw_model_config)
local function new_model() return llama.new(model_config, device) end

local train_inputs, train_targets = make_batch(seeds.data, vocabulary, batch, time)
local validation_inputs, validation_targets = make_batch(seeds.validation, vocabulary, batch, time)
local function loss_for(model, inputs, targets)
    local logits = model(inputs)
    return sm.nn.cross_entropy(logits:reshape({ batch * time, vocabulary }),
        targets:reshape({ batch * time }))
end

local function validation(model)
    return sm.no_grad(function() return loss_for(model, validation_inputs, validation_targets):get() end)
end

local function timed_validation(model)
    local loss = validation(model)
    local median_ms = measure(function()
        sm.no_grad(function() loss_for(model, validation_inputs, validation_targets) end)
    end, 1, 5)
    return loss, median_ms
end

local function train_step(model, optimizer)
    optimizer:zero_grad()
    synchronize()
    local started = now()
    local loss = loss_for(model, train_inputs, train_targets)
    local value = loss:get()
    synchronize()
    local forward_ms = now() - started
    started = now()
    loss:backward()
    synchronize()
    local backward_ms = now() - started
    started = now()
    optimizer:step()
    synchronize()
    local optimizer_ms = now() - started
    return value, forward_ms, backward_ms, optimizer_ms,
        forward_ms + backward_ms + optimizer_ms
end

local function engine_revision()
    local env = os.getenv("SNOWMOON_ENGINE_REVISION")
    if env ~= nil and env ~= "" then return env end
    local process = io.popen("git rev-parse HEAD 2>/dev/null", "r")
    if process then
        local revision = process:read("*l")
        process:close()
        if revision and revision ~= "" then
            local status = io.popen("git status --porcelain 2>/dev/null", "r")
            local dirty = ""
            if status then
                dirty = status:read("*a") or ""
                status:close()
            end
            return revision .. (dirty ~= "" and "-dirty" or "")
        end
    end
    return "unrecorded"
end

local revision = engine_revision()
local hardware = sm.diagnostics.hardware(device)
local backend = {
    device = device,
    precision = "float32",
    matmul_precision = "float32",
    tf32_override = os.getenv("NVIDIA_TF32_OVERRIDE") or "unset",
    openblas_threads = os.getenv("OPENBLAS_NUM_THREADS") or "unset",
    omp_threads = os.getenv("OMP_NUM_THREADS") or "unset",
}
local config = {
    model = raw_model_config,
    optimization = { optimizer = "AdamW", lr = lr, weight_decay = weight_decay },
    training = { batch = batch, time = time, steps = steps, resume_at = resume_at },
    dataset = { kind = "synthetic-lehmer-token-fixture-v1" },
    seeds = seeds,
}
local function flat_numbers(value)
    local raw = value:to_table({ flat = true })
    local result = {}
    for index = 1, #raw do result[index] = tonumber(raw[index]) end
    return result
end
local dataset = {
    identity = "snowmoon-stage4-synthetic-lehmer-v1",
    kind = "synthetic-lehmer",
    batch = batch,
    time = time,
    vocabulary = vocabulary,
    tokens_per_step = batch * time,
    fixture_hash = sm.diagnostics.config_hash({
        train = { inputs = flat_numbers(train_inputs), targets = flat_numbers(train_targets) },
        validation = { inputs = flat_numbers(validation_inputs), targets = flat_numbers(validation_targets) },
    }),
}
local checkpoint_path = os.tmpname()
os.remove(checkpoint_path)
local planned = sm.diagnostics.preflight({
    engine_revision = revision,
    config = config,
    dataset = dataset,
    seeds = seeds,
    rank = 0,
    world_size = 1,
    device = device,
    precision = "float32",
    steps = steps,
    tokens_per_step = batch * time,
    checkpoint_path = checkpoint_path,
    backend = backend,
    hardware = hardware,
})
assert(planned.passed == true and planned.total_tokens == steps * batch * time)

-- Uninterrupted training run: timed raw rows, throughput, and peak memory.
local model = new_model()
local optimizer = sm.optim.AdamW(model:parameters(), { lr = lr, weight_decay = weight_decay })
local validation_initial, eval_initial_ms = timed_validation(model)
local rows = {}
local lua_heap_peak_kb = collectgarbage("count")
local total_tokens = steps * batch * time
synchronize()
local training_started = now()
for step = 1, steps do
    local loss, forward_ms, backward_ms, optimizer_ms, total_ms = train_step(model, optimizer)
    assert(loss == loss and loss < math.huge, "diagnostics training loss became non-finite")
    rows[step] = { step = step, loss = loss, forward_ms = forward_ms, backward_ms = backward_ms,
        optimizer_ms = optimizer_ms, total_ms = total_ms }
    local heap = collectgarbage("count")
    if heap > lua_heap_peak_kb then lua_heap_peak_kb = heap end
end
synchronize()
local wall_ms = now() - training_started
local wall_seconds = wall_ms / 1000
assert(wall_seconds > 0, "training wall time must be positive")
local validation_final, eval_final_ms = timed_validation(model)
assert(validation_final < validation_initial, "diagnostics validation loss did not decrease")
local final_heap_kb = collectgarbage("count")
if final_heap_kb > lua_heap_peak_kb then lua_heap_peak_kb = final_heap_kb end

local memory = sm.diagnostics.memory(device)
memory.lua_heap_peak_sampled_kb = lua_heap_peak_kb
memory.lua_heap_peak_sampled_bytes = lua_heap_peak_kb * 1024
if device == "cpu" then
    memory.peak_available = true
    memory.peak_scope = "sampled-lua-heap-after-step-and-eval"
    memory.sampled_peak_bytes = lua_heap_peak_kb * 1024
end

-- Parameter definitions for 6ND are explicit: total unique trainable versus
-- non-embedding/non-head trainable parameters.
local seen_parameters = {}
local parameters_total, parameters_non_embedding = 0, 0
for name, parameter in model:named_parameters() do
    if not seen_parameters[parameter] then
        seen_parameters[parameter] = true
        local count = parameter:numel()
        parameters_total = parameters_total + count
        if not name:match("^embed%.") and not name:match("^head%.") then
            parameters_non_embedding = parameters_non_embedding + count
        end
    end
end
assert(parameters_total == model:num_parameters(true) and parameters_total > 0
    and parameters_non_embedding > 0)

-- Mid-run checkpoint save/load timing, preflight, and resume parity.
local interrupted = new_model()
local interrupted_optimizer = sm.optim.AdamW(interrupted:parameters(), { lr = lr, weight_decay = weight_decay })
for _ = 1, resume_at do train_step(interrupted, interrupted_optimizer) end
local save_ms = measure(function()
    sm.checkpoint.save(checkpoint_path, { model = interrupted, optimizer = interrupted_optimizer },
        { overwrite = true })
end, 1, 3)
local resumed_preflight = sm.diagnostics.preflight({
    config = config, dataset = dataset, seeds = seeds, device = device, precision = "float32",
    steps = steps, tokens_per_step = batch * time, engine_revision = revision,
    checkpoint_path = checkpoint_path, resume_from = checkpoint_path,
    backend = backend, hardware = hardware,
})
assert(resumed_preflight.passed == true and resumed_preflight.checkpoint.resume_bytes > 0)
local loaded_model = new_model()
local loaded_optimizer = sm.optim.AdamW(loaded_model:parameters(), { lr = lr, weight_decay = weight_decay })
local load_ms = measure(function()
    sm.checkpoint.load(checkpoint_path, { model = loaded_model, optimizer = loaded_optimizer })
end, 1, 3)
local checkpoint_load_error = 0
for index, parameter in ipairs(interrupted:parameters()) do
    local error_value = (parameter - loaded_model:parameters()[index]):abs():max():get()
    if error_value > checkpoint_load_error then checkpoint_load_error = error_value end
end
assert(checkpoint_load_error == 0, "checkpoint load did not restore parameters exactly")
for step = resume_at + 1, steps do train_step(loaded_model, loaded_optimizer) end
local resumed_validation = validation(loaded_model)
local resume_parameter_error = 0
for index, parameter in ipairs(model:parameters()) do
    local error_value = (parameter - loaded_model:parameters()[index]):abs():max():get()
    if error_value > resume_parameter_error then resume_parameter_error = error_value end
end
local resume_loss_error = math.abs(resumed_validation - validation_final)
local resume_tolerance = 1e-5
assert(resume_parameter_error <= resume_tolerance and resume_loss_error <= resume_tolerance,
    "resumed diagnostics run differs from uninterrupted run")
local checkpoint_bytes
do
    local file = assert(io.open(checkpoint_path, "rb"))
    local size = file:seek("end")
    file:close()
    checkpoint_bytes = size
end
os.remove(checkpoint_path)

-- Roofline/bandwidth/overhead probes on the named backend with fixed shapes.
local copy_bytes = (device == "cuda" and 32 or 16) * 1024 * 1024
local copy_count = copy_bytes / 4
local copy_source = sm.zeros({ copy_count }, { device = device, dtype = "float32" })
local copy_destination = sm.zeros({ copy_count }, { device = device, dtype = "float32" })
local copy_ms = measure(function()
    sm.no_grad(function() copy_destination:copy_(copy_source) end)
end, 1, 5)
local copy_gbps = 2 * copy_bytes / (copy_ms / 1000) / 1e9
copy_source, copy_destination = nil, nil

local tiny_count, tiny_iterations = 256, device == "cuda" and 500 or 2000
local tiny_left = sm.ones({ tiny_count }, { device = device, dtype = "float32" })
local tiny_right = sm.ones({ tiny_count }, { device = device, dtype = "float32" })
for _ = 1, 10 do local value = tiny_left + tiny_right end
synchronize()
local tiny_started = now()
for _ = 1, tiny_iterations do local value = tiny_left + tiny_right end
synchronize()
local tiny_op_us = (now() - tiny_started) * 1000 / tiny_iterations

local matmul_size = device == "cuda" and 2048 or 512
local matmul_left = sm.full({ matmul_size, matmul_size }, 0.5, { device = device, dtype = "float32" })
local matmul_right = sm.full({ matmul_size, matmul_size }, 0.25, { device = device, dtype = "float32" })
local matmul_ms = measure(function()
    local output = sm.matmul(matmul_left, matmul_right)
    assert(output:shape()[1] == matmul_size)
end, 2, 5)
local matmul_tflops = 2 * matmul_size * matmul_size * matmul_size / (matmul_ms / 1000) / 1e12
matmul_left, matmul_right = nil, nil

local pcie_probe, host_to_device_gbps, device_to_host_gbps, pcie_bytes
if device == "cuda" then
    pcie_probe = "pageable_copy"
    pcie_bytes = 16 * 1024 * 1024
    local host = sm.zeros({ pcie_bytes / 4 }, { device = "cpu", dtype = "float32" })
    local device_buffer = sm.zeros({ pcie_bytes / 4 }, { device = "cuda", dtype = "float32" })
    local h2d_ms = measure(function()
        sm.no_grad(function() device_buffer:copy_(host) end)
    end, 1, 5)
    local d2h_ms = measure(function()
        sm.no_grad(function() host:copy_(device_buffer) end)
    end, 1, 5)
    host_to_device_gbps = pcie_bytes / (h2d_ms / 1000) / 1e9
    device_to_host_gbps = pcie_bytes / (d2h_ms / 1000) / 1e9
    host, device_buffer = nil, nil
else
    pcie_probe = "skipped"
end

local kernel_ceiling_source = ("measured-dense-matmul-f32-square-%d-%s"):format(matmul_size, device)
local tolerance = 1e-5
local efficiency_total = sm.diagnostics.training_efficiency({
    parameters = parameters_total,
    tokens = total_tokens,
    seconds = wall_seconds,
    parameter_definition = "unique_trainable_parameters_including_embeddings",
    theoretical_peak_tflops = theoretical_tflops,
    theoretical_source = theoretical_tflops and "command-line" or nil,
    kernel_ceiling_tflops = matmul_tflops,
    kernel_source = kernel_ceiling_source,
})
local efficiency_non_embedding = sm.diagnostics.training_efficiency({
    parameters = parameters_non_embedding,
    tokens = total_tokens,
    seconds = wall_seconds,
    parameter_definition = "unique_trainable_parameters_excluding_embed_and_head",
    theoretical_peak_tflops = theoretical_tflops,
    theoretical_source = theoretical_tflops and "command-line" or nil,
    kernel_ceiling_tflops = matmul_tflops,
    kernel_source = kernel_ceiling_source,
})

local provenance = sm.diagnostics.provenance({
    engine_revision = revision,
    config = config,
    dataset = dataset,
    seeds = seeds,
    rank = 0,
    world_size = 1,
    backend = backend,
    hardware = hardware,
})

print(("STAGE4 diagnostics_provenance engine_version=%s engine_revision=%s config_hash=%s dataset_identity=%s seed_model=%d seed_data=%d seed_validation=%d rank=0 world_size=1 device=%s precision=float32")
    :format(provenance.engine.version, provenance.engine.revision, provenance.config_hash,
        provenance.dataset.identity, seeds.model, seeds.data, seeds.validation, device))
print("STAGE4 diagnostics_provenance_json " .. sm.json.encode(provenance))
print("STAGE4 diagnostics_memory_json " .. sm.json.encode(memory))
for _, row in ipairs(rows) do
    print(("STAGE4 diagnostics_train_row step=%d loss=%.9g forward_ms=%.4f backward_ms=%.4f optimizer_ms=%.4f total_ms=%.4f tokens_per_sec=%.2f")
        :format(row.step, row.loss, row.forward_ms, row.backward_ms, row.optimizer_ms,
            row.total_ms, (batch * time) / (row.total_ms / 1000)))
end
print(("STAGE4 diagnostics_eval_row phase=initial loss=%.9g elapsed_ms=%.4f")
    :format(validation_initial, eval_initial_ms))
print(("STAGE4 diagnostics_eval_row phase=final loss=%.9g elapsed_ms=%.4f")
    :format(validation_final, eval_final_ms))
print(("STAGE4 diagnostics_resume_row save_ms=%.4f load_ms=%.4f checkpoint_bytes=%d preflight_passed=true resume_parameter_error=%.9g resume_loss_error=%.9g")
    :format(save_ms, load_ms, checkpoint_bytes, resume_parameter_error, resume_loss_error))
print(("STAGE4 diagnostics_roofline_result passed=true device=%s copy_probe=%s copy_bytes=%d copy_gbps=%.6f copy_ms=%.4f tiny_probe=add_%d tiny_op_us=%.4f matmul_probe=square_%d_f32 matmul_ms=%.4f matmul_tflops=%.6f pcie_probe=%s")
    :format(device, device == "cuda" and "device_copy" or "cpu_copy", copy_bytes, copy_gbps,
        copy_ms, tiny_count, tiny_op_us, matmul_size, matmul_ms, matmul_tflops, pcie_probe))
if device == "cuda" then
    print(("STAGE4 diagnostics_roofline_pcie pcie_bytes=%d host_to_device_gbps=%.6f device_to_host_gbps=%.6f")
        :format(pcie_bytes, host_to_device_gbps, device_to_host_gbps))
end

local fields = {
    "passed=true",
    "device=" .. device,
    "precision=float32",
    "engine_revision=" .. provenance.engine.revision,
    "config_hash=" .. provenance.config_hash,
    "dataset_identity=" .. provenance.dataset.identity,
    ("steps=%d"):format(steps),
    ("tokens_per_step=%d"):format(batch * time),
    ("total_tokens=%d"):format(total_tokens),
    ("wall_seconds=%.6f"):format(wall_seconds),
    ("tokens_per_sec=%.6f"):format(efficiency_total.tokens_per_sec),
    ("parameter_count_total=%d"):format(parameters_total),
    ("parameter_count_non_embedding=%d"):format(parameters_non_embedding),
    ("flops_6nd_total=%.9g"):format(efficiency_total.flops),
    ("flops_6nd_non_embedding=%.9g"):format(efficiency_non_embedding.flops),
    ("achieved_tflops_total=%.9g"):format(efficiency_total.achieved_tflops),
    ("achieved_tflops_non_embedding=%.9g"):format(efficiency_non_embedding.achieved_tflops),
    "mfu_denominator_kernel=measured_dense_matmul_f32",
    ("mfu_kernel_total_percent=%.9g"):format(efficiency_total.mfu.kernel_ceiling.mfu_percent),
    ("mfu_kernel_non_embedding_percent=%.9g"):format(efficiency_non_embedding.mfu.kernel_ceiling.mfu_percent),
    ("matmul_probe_tflops=%.9g"):format(matmul_tflops),
    ("validation_initial=%.9g"):format(validation_initial),
    ("validation_final=%.9g"):format(validation_final),
    ("eval_initial_ms=%.4f"):format(eval_initial_ms),
    ("eval_final_ms=%.4f"):format(eval_final_ms),
    ("checkpoint_save_ms=%.4f"):format(save_ms),
    ("checkpoint_load_ms=%.4f"):format(load_ms),
    ("checkpoint_bytes=%d"):format(checkpoint_bytes),
    "preflight_passed=true",
    "resume_preflight_passed=true",
    "checkpoint_roundtrip_passed=true",
    "resume_parity_passed=true",
    ("tolerance=%g"):format(resume_tolerance),
    ("checkpoint_load_error=%.9g"):format(checkpoint_load_error),
    ("resume_parameter_error=%.9g"):format(resume_parameter_error),
    ("resume_loss_error=%.9g"):format(resume_loss_error),
}
if efficiency_total.mfu.theoretical.available then
    fields[#fields + 1] = "mfu_denominator_theoretical=command_line"
    fields[#fields + 1] = ("mfu_theoretical_total_percent=%.9g")
        :format(efficiency_total.mfu.theoretical.mfu_percent)
    fields[#fields + 1] = ("mfu_theoretical_non_embedding_percent=%.9g")
        :format(efficiency_non_embedding.mfu.theoretical.mfu_percent)
else
    fields[#fields + 1] = "mfu_denominator_theoretical=unavailable"
end
print("STAGE4 diagnostics_result " .. table.concat(fields, " "))
