-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cli = require("examples.cli")("shakespeare_char", [[
Usage: luajit examples/tiny_gpt/shakespeare_char.lua [options]

Train the six-layer Shakespeare character model on a local corpus.

  --data PATH               Corpus file (default: build/tiny-shakespeare.txt)
  --config PATH             Read a versioned Lua settings table
  --device cpu|cuda         Training device (default: cpu)
  --steps N                 Total update target, including resumed updates (default: 1)
  --microbatch N            Examples per microbatch, a divisor of 64 (default: 4)
  --validation-batches N    Batches per validation pass (default: 1)
  --validation-every N      Validate every N updates and at the end (default: 250)
  --context N               Tokens per example (default: 256)
  --dropout P               Dropout probability (default: 0.2)
  --seed N                  Model initialization seed (default: 1337)
  --matmul-precision TYPE   float32 or bfloat16 (default: float32)
  --activation-precision TYPE  float32 or bfloat16 (default: float32)
  --attention MODE          eager or tiled (default: eager)
  --remat MODE              off, gelu, or auto (default: off)
  --checkpoint PATH         Save the latest training state to this file
  --resume PATH             Continue from this checkpoint using the same recipe
  --init-from PATH          Start a new run with native or Safetensors model weights
  --export-settings PATH    Regenerate the readable settings from a checkpoint
  --checkpoint-every N      Save every N updates and at the end (default: 250)
  --best-checkpoint PATH    Save the best validation checkpoint to a separate file
  --overwrite               Allow replacement of existing output files
  -h, --help                Show this help and exit
]], {
    "data", "steps", "device", "microbatch", "validation-batches",
    "checkpoint", "resume", "checkpoint-every",
}, { "best-checkpoint", "config", "context", "dropout", "seed", "matmul-precision", "activation-precision", "attention",
    "remat", "export-settings", "init-from", "validation-every" },
    { overwrite = true })

local settings = require("examples.run_settings")
local recipe = { recipe = "shakespeare-char-v1", width = 384, heads = 6, layers = 6, batch = 64 }
local setting_names = { "data", "steps", "device", "microbatch", "validation-batches", "validation-every", "checkpoint-every", "context",
    "dropout", "seed", "matmul-precision", "activation-precision", "attention", "remat" }
local options, positional = cli.read(arg)
local checkpoint = require("examples.tiny_gpt.shakespeare_checkpoint")
local files = require("snowmoon.core.checkpoint_file")
local function parent(path) return path:match("^(.*[/])[^/]+$") or "./" end

local resume = options.resume ~= "" and options.resume or nil -- Positional benchmark placeholder.
local init_from = options["init-from"]
if resume and init_from then cli.fail("--resume and --init-from are mutually exclusive") end
local embedded_source, embedded, config_path
local function read_settings()
    if options["export-settings"] then
        for key in pairs(options) do
            assert(key == "export-settings" or key == "overwrite", "--export-settings is a separate action")
        end
        local path = files.absolute(options["export-settings"])
        local source = assert(checkpoint.settings(path), "checkpoint has no embedded settings")
        settings.decode(source, path)
        settings.export(path, source, true)
        os.exit(0)
    end
    if resume then
        resume = files.absolute(resume)
        embedded_source = checkpoint.settings(resume)
        if embedded_source then embedded = settings.decode(embedded_source, resume) end
    end
    config_path = options.config and files.absolute(options.config)
    local explicit = config_path and settings.read(config_path)
    if embedded and explicit then settings.require_matching(embedded, explicit) end
    local sources, saved = {}, embedded or explicit
    for _, key in ipairs(setting_names) do
        if options[key] ~= nil then sources[key] = positional and "positional" or "flag"
        elseif saved and saved[key] ~= nil then sources[key] = embedded and "checkpoint" or "config"
        else sources[key] = "default" end
    end
    local overrides = settings.merge(nil, options, setting_names, recipe, saved)
    if embedded and not options.data then error("checkpoint has no portable corpus path; pass --data", 0) end
    if sources.data ~= "flag" and sources.data ~= "positional" and saved and saved["data-base"] == "checkpoint" then
        assert(type(options.data) == "string", "invalid checkpoint corpus path")
        options.data = parent(embedded and resume or config_path) .. options.data
    end
    return overrides, saved, sources
end
local ok, overrides, recorded, sources = pcall(read_settings)
if not ok then cli.fail(overrides) end
local steps = cli.integer(options, "steps", positional and 5000 or 1, 5000)
local device = cli.device(options.device, positional and "cuda" or "cpu")
local microbatch = cli.integer(options, "microbatch", 4)
local eval_batches = cli.integer(options, "validation-batches", positional and 200 or 1)
local validation_every = cli.integer(options, "validation-every", 250, 2^53 - 1)
local batch = recipe.batch
if batch % microbatch ~= 0 then cli.fail("--microbatch must divide 64") end
local save = options.checkpoint
local best = options["best-checkpoint"] or os.getenv("SNOWMOON_CHAR_BEST_CHECKPOINT")
local interval = cli.integer(options, "checkpoint-every", 250)
local config = { width = recipe.width, heads = recipe.heads, layers = recipe.layers,
    context = cli.integer(options, "context", tonumber(os.getenv("SNOWMOON_CHAR_CONTEXT") or "256")),
    dropout = tonumber(options.dropout or os.getenv("SNOWMOON_CHAR_DROPOUT") or "0.2"),
    seed = cli.integer(options, "seed", 1337, 2147483646),
    matmul_precision = options["matmul-precision"] or os.getenv("SNOWMOON_CHAR_MATMUL") or "float32",
    activation_precision = options["activation-precision"] or "float32",
    remat = options.remat or "off",
    attention_kernel = options.attention or os.getenv("SNOWMOON_CHAR_ATTENTION") or "eager" }
if not config.dropout or config.dropout ~= config.dropout or config.dropout < 0 or config.dropout >= 1 then
    cli.fail("--dropout must be a number in [0, 1)")
end

local sm = require("snowmoon")
local shakespeare = require("examples.tiny_gpt.shakespeare_data")
local training = require("examples.tiny_gpt.shakespeare_char_training")
local ffi = require("ffi")

local save_replace, best_replace = options.overwrite == true, options.overwrite == true
local function check_paths()
    local corpus = files.absolute(options.data or "build/tiny-shakespeare.txt")
    if init_from then init_from = files.absolute(init_from) end
    if save then save = files.destination(save) end
    if best then best = files.destination(best) end
    local outputs = {}
    for _, path in pairs({ latest = save, best = best }) do
        for _, target in ipairs({ path, path .. ".settings.lua" }) do
            assert(not outputs[target] and target ~= corpus and target ~= init_from
                and (target ~= resume or (target == save and save_replace)),
                "checkpoint outputs must be separate from inputs and other outputs (use --overwrite to replace --resume): " .. target)
            assert(target ~= config_path or (save_replace and target == path .. ".settings.lua"),
                "checkpoint output would replace the input settings: " .. target)
            outputs[target] = true
            if not options.overwrite then files.require_new(target) end
        end
    end
    return corpus
end
local paths_ok, corpus = pcall(check_paths)
if not paths_ok then cli.fail(corpus) end

local operation_profile = os.getenv("SNOWMOON_CHAR_OP_PROFILE")
if operation_profile then
    config.profile = require("benchmarks.shakespeare_char.operation_profile")(
        operation_profile, os.getenv("SNOWMOON_CHAR_HOST_PROFILE") == "1")
end
io.stdout:setvbuf("line")
local data = shakespeare(corpus)
local fingerprint = { algo = "polynomial-257-65599", version = 1, value = data:fingerprint() }
if embedded then
    assert(#settings.differences(embedded["data-fingerprint"], fingerprint) == 0, "checkpoint corpus fingerprint mismatch")
end
local run = training(data, config, device, batch, microbatch)
if embedded then
    assert(#settings.differences(embedded.compatibility, run.compatibility) == 0, "checkpoint compatibility settings mismatch")
end
if resume then run:load(resume, steps, embedded_source) end
if init_from then run:init_from(init_from) end

ffi.cdef[[
struct sm_char_time { long sec, nsec; };
int clock_gettime(int clock, struct sm_char_time *time);
int cudaProfilerStart(void);
int cudaProfilerStop(void);
]]
local clock = ffi.new("struct sm_char_time[1]")
local clock_id = assert(({ Linux = 1, OSX = 6 })[ffi.os], "unsupported monotonic clock")
local function now()
    assert(ffi.C.clock_gettime(clock_id, clock) == 0, "clock_gettime failed")
    return tonumber(clock[0].sec) + tonumber(clock[0].nsec) / 1e9
end
local cuda = device == "cuda" and require("snowmoon.backend.cuda.runtime").load()
local resolved, environment, previous_segments, changes, start_update
if save or best or recorded then
    resolved = { format = 1, steps = steps, device = device, microbatch = microbatch,
        ["validation-batches"] = eval_batches, ["validation-every"] = validation_every,
        ["checkpoint-every"] = interval, context = config.context,
        dropout = config.dropout, seed = config.seed, ["matmul-precision"] = config.matmul_precision,
        ["activation-precision"] = config.activation_precision,
        attention = config.attention_kernel, remat = config.remat, ["data-fingerprint"] = fingerprint, overrides = overrides,
        compatibility = run.compatibility, sources = sources }
    for name, value in pairs(recipe) do resolved[name] = value end
    for key, variable in pairs({ context = "SNOWMOON_CHAR_CONTEXT", dropout = "SNOWMOON_CHAR_DROPOUT",
        ["matmul-precision"] = "SNOWMOON_CHAR_MATMUL", attention = "SNOWMOON_CHAR_ATTENTION" }) do
        if sources[key] == "default" and os.getenv(variable) then sources[key] = "environment" end
    end
    environment = settings.environment(cuda)
    environment.device, environment.compute_precision = device, config.matmul_precision
    if sources.data == "flag" or sources.data == "positional" then resolved.data = options.data end
    settings.report(recorded, resolved, environment, overrides)
    previous_segments = embedded and embedded.runtime_segments or {}
    changes, start_update = {}, run.step
    if embedded then
        for _, key in ipairs(setting_names) do
            local previous = embedded[key]
            if key == "validation-every" and previous == nil then previous = 250 end
            if key ~= "data" and previous ~= resolved[key] then
                changes[#changes + 1] = { field = key, old = previous, new = resolved[key], source = sources[key] }
            end
        end
    end
end

local function snapshot(path)
    local directory = parent(path)
    resolved.data = corpus:sub(1, #directory) == directory and corpus:sub(#directory + 1) or nil
    resolved["data-base"] = resolved.data and "checkpoint" or nil
    if not resolved.data then
        local working = files.absolute(".") .. "/"
        if corpus:sub(1, #working) == working then
            resolved.data, resolved["data-base"] = corpus:sub(#working + 1), "cwd"
        end
    end
    resolved["completed-update"] = run.step
    local segments = { unpack(previous_segments) }
    if run.step > start_update then
        segments[#segments + 1] = { from_update = start_update, to_update = run.step,
            environment = environment, changes = changes }
    end
    resolved.runtime_segments = segments
    return settings.encode(resolved)
end
local profile = os.getenv("SNOWMOON_CHAR_PROFILE") == "1"
local profile_step = tonumber(os.getenv("SNOWMOON_CHAR_PROFILE_STEP") or "2")
if profile then
    assert(cuda and profile_step and profile_step % 1 == 0 and profile_step >= 2 and profile_step <= steps - run.step,
        "expected a CUDA profile update after the first update")
end
assert(not config.profile or profile, "operation annotations require CUDA profiling")
local function sync()
    if cuda then cuda.check(cuda.cudart.cudaDeviceSynchronize(), "finish training updates") end
end

print(("Shakespeare char | %s float32 | %d parameters | %d layers | width %d | context %d | batch %d (%d × %d) | dropout %.2f")
    :format(device, run.parameter_count, config.layers, config.width, config.context, batch, run.accumulation, microbatch, config.dropout))
if config.matmul_precision == "bfloat16" then print("Training matmul | BF16 compute | FP32 output") end
if config.activation_precision == "bfloat16" then
    print("Training activations | BF16 GELU and fused causal attention probabilities | FP32 validation")
end
if config.attention_kernel == "tiled" then print("Training attention | native tiled CUDA | direct softmax row sum") end
if config.remat ~= "off" then print("Training remat | " .. config.remat) end
print("Quality run " .. sm.json.encode({ format = 1, recipe = run.recipe, device = device, start_update = run.step,
    final_update = steps, context = config.context, batch = batch, validation_batches = eval_batches,
    validation_every = validation_every }))

local function report_validation()
    sync()
    local start = now()
    local loss = run:validation(eval_batches)
    print(("Validation %d | loss %.8f | %.3f s | %d batches of %d"):format(run.step, loss, now() - start, eval_batches, batch))
    print(("Quality loss %d %.17g"):format(run.step, loss))
    return loss
end

local function save_latest(loss)
    local source = snapshot(save)
    local validation = loss and { loss = loss, batches = eval_batches } or nil
    run:save(save, validation, save_replace, source)
    settings.export(save, source, save_replace)
    save_replace = true
end

local function save_best(loss)
    if not best or run.step == 0 then return end
    local source = snapshot(best)
    if run:save_best(best, loss, eval_batches, best_replace, source) then
        settings.export(best, source, best_replace)
        best_replace = true
        print(("Best checkpoint | update %d | loss %.8f | %s"):format(run.step, loss, best))
    end
end

local initial_loss = report_validation()
local expected_loss = os.getenv("SNOWMOON_CHAR_RESUME_LOSS")
if expected_loss then
    assert(resume and ("%.8f"):format(initial_loss) == expected_loss, "resumed validation loss differs from checkpoint log")
    print(("PASS checkpoint replay at update %d | validation loss %s"):format(run.step, expected_loss))
end
save_best(initial_loss)
if run.step == steps then return end
local elapsed, start_step = 0, run.step
for step = start_step + 1, steps do
    if profile and step == start_step + profile_step then
        cuda.check(cuda.cudart.cudaProfilerStart(), "start Shakespeare profile")
        if config.profile then config.profile.active = true end
    end
    local start = now()
    local mean, norm, lr = run:update()
    sync()
    elapsed = elapsed + now() - start
    if profile and step == start_step + profile_step then
        if config.profile then config.profile.active = false end
        cuda.check(cuda.cudart.cudaProfilerStop(), "stop Shakespeare profile")
    end
    if step == start_step + 1 or step % 10 == 0 or step == steps or os.getenv("SNOWMOON_CHAR_REPORT_EACH") then
        print(("Step %d/%d | train %.8f | grad norm %.7f | lr %.8g"):format(step, steps, mean, norm, lr))
    end
    local save_due = save and (step % interval == 0 or step == steps)
    if step % validation_every == 0 or step == steps then
        local validated, loss = pcall(report_validation)
        if save_due then save_latest(validated and loss or nil) end
        if not validated then error(loss, 0) end
        save_best(loss)
    elseif save_due then
        save_latest()
    end
end
local tokens = (steps - start_step) * batch * config.context
local memory = cuda and sm.memory.stats()
print(("Training | %d tokens | %.3f s | %.1f tokens/s | peak allocated %d bytes | peak reserved %d bytes")
    :format(tokens, elapsed, tokens / elapsed, memory and memory.peak_allocated_bytes or 0,
        memory and memory.peak_reserved_bytes or 0))
