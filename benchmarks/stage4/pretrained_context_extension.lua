-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Usage: luajit benchmarks/stage4/pretrained_context_extension.lua DEVICE MODEL_DIR ARM SEED UPDATES OUTPUT [STOP [RESUME]]
local sm = require("snowmoon")
local gpt_neo = require("examples.tinystories.gpt_neo")
local workload = require("benchmarks.stage4.retrieval_workload")
local now = require("benchmarks.clock")
local files = require("snowmoon.core.checkpoint_file")
local fingerprint = require("examples.data_fingerprint")
local inputs = require("benchmarks.stage4.tinystories_inputs")
local protocol = require("benchmarks.stage4.context_extension_protocol")
io.stdout:setvbuf("line")

local device, directory, arm, seed_arg, updates_arg, output, stop_arg, resume = unpack(arg)
assert(#arg >= 6 and #arg <= 8, "expected DEVICE MODEL_DIR ARM SEED UPDATES OUTPUT [STOP [RESUME]]")
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")
local short, long = workload.lengths[1], workload.lengths[#workload.lengths]
assert(arm == "short" or arm == "long", "arm must be short or long")
local context = arm == "short" and short or long
local default_evaluations = short .. "," .. long
local evaluation_ids = os.getenv("SNOWMOON_CONTEXT_EVAL_LENGTHS") or default_evaluations
local evaluation_lengths = protocol.contexts(evaluation_ids)
assert(evaluation_lengths[1] == short and evaluation_lengths[#evaluation_lengths] == long,
    "context-extension evaluation must include both training contexts as endpoints")
local seed, updates = tonumber(seed_arg), tonumber(updates_arg)
local stop = tonumber(stop_arg or updates_arg)
assert(seed and seed >= 0 and seed <= 2^31 - 1 and seed % 1 == 0, "expected an exact nonnegative seed")
assert(updates and updates >= 1 and updates <= 10000 and updates % 1 == 0, "expected 1 through 10000 updates")
assert(stop and stop >= 1 and stop <= updates and stop % 1 == 0, "invalid checkpoint stop")
local batch = workload.batch_size
local microbatch = tonumber(os.getenv("SNOWMOON_CONTEXT_MICROBATCH") or batch)
assert(microbatch and microbatch >= 1 and microbatch % 1 == 0 and batch % microbatch == 0,
    "SNOWMOON_CONTEXT_MICROBATCH must divide the effective batch")
local collection = os.getenv("SNOWMOON_CONTEXT_COLLECTION") or (device == "cpu" and "scope" or "auto")
assert(collection == "auto" or collection == "scope", "SNOWMOON_CONTEXT_COLLECTION must be auto or scope")
local remat = os.getenv("SNOWMOON_CONTEXT_REMAT") or "off"
assert(remat == "off" or remat == "attention", "SNOWMOON_CONTEXT_REMAT must be off or attention")
files.require_new(files.destination(output))

local suite = os.getenv("SNOWMOON_RETRIEVAL_SUITE") or "default"
local pinned = os.getenv("SNOWMOON_CONTEXT_PINNED") or "0"
assert(pinned == "0" or pinned == "1", "SNOWMOON_CONTEXT_PINNED must be 0 or 1")
local initial_weights = pinned == "1"
    and inputs.verify_pinned_model(directory, "benchmarks/stage4/tinystories_reference.json") or nil
local model = gpt_neo.from_pretrained(directory,
    { device = device, context = long, weights = initial_weights and "engine.safetensors" or nil })
local data = workload.prepare(sm.tokenizer.from_pretrained(directory), { suite = suite })
local config_identity = fingerprint(sm.json.encode(model.config))
local rate = 1e-4
local optimizer = sm.optim.AdamW(model:parameters(), { lr = rate, weight_decay = 0.01 })
local completed = 0
local run = {}
local remat_report = {}
local remat_options = { mode = remat, report = remat_report }

function run:state_dict()
    return { format = 1, arm = arm, seed = seed, updates = updates, device = device,
        suite = suite, dataset_identity = data.identity, config_identity = config_identity, completed = completed,
        microbatch = microbatch ~= batch and microbatch or nil, remat = remat ~= "off" and remat or nil,
        initial_weights = initial_weights, evaluation_contexts = evaluation_ids ~= default_evaluations and evaluation_ids or nil }
end

function run:prepare_load_state_dict(saved)
    assert(saved.format == 1 and saved.arm == arm and saved.seed == seed and saved.updates == updates
        and saved.device == device and (saved.suite or "default") == suite
        and saved.dataset_identity == data.identity
        and saved.config_identity == config_identity, "context-extension run settings mismatch")
    assert((saved.microbatch == nil and batch or saved.microbatch) == microbatch
        and (saved.remat == nil and "off" or saved.remat) == remat,
        "context-extension microbatch or recomputation setting mismatch")
    assert(saved.initial_weights == initial_weights and (saved.evaluation_contexts or default_evaluations) == evaluation_ids,
        "context-extension starting weights or evaluation lengths mismatch")
    local step = saved.completed
    assert(type(step) == "number" and step >= 1 and step % 1 == 0 and step < stop,
        "checkpoint progress must precede the requested stop")
    return function() completed = step end
end

local components = { model = model, optimizer = optimizer, run = run }
local previous_checkpoint = "base"
if resume then
    previous_checkpoint = inputs.sha256(resume)
    sm.checkpoint.load(resume, components)
    assert(previous_checkpoint == inputs.sha256(resume), "context-extension checkpoint changed during restore")
end

local function synchronize()
    if device == "cuda" then sm.cuda.synchronize() end
end

local function objective(ids, targets)
    local logits = model(ids, { last_logits_only = true }):select(2, 1)
    return sm.nn.cross_entropy(logits, targets)
end

local function backward_microbatch(ids, targets)
    local loss = sm.remat_scope(remat_options, objective, ids, targets)
    if microbatch ~= batch then loss = loss * (microbatch / batch) end
    local value = loss:get()
    assert(value == value and value >= 0 and value < math.huge, "nonfinite context-extension training loss")
    loss:backward()
    return value
end

local function train_update(update)
    local ids, targets, examples = workload.training_batch(data, device, context, seed, update)
    optimizer:zero_grad()
    local value = 0
    if microbatch == batch then
        value = backward_microbatch(ids, targets)
    else
        for row = 1, batch, microbatch do
            local last = row + microbatch - 1
            local input, target = ids:slice(1, row, last), targets:slice(1, row, last)
            local partial
            if collection == "scope" then
                partial = sm.memory.scope(backward_microbatch, input, target)
            else
                partial = backward_microbatch(input, target)
            end
            value = value + partial
        end
    end
    optimizer:step()
    return value, examples
end

synchronize()
sm.memory.scope(function() end)
sm.memory.reset_peak(device)
local first = completed + 1
local started = now()
for update = first, stop do
    local before = sm.memory.stats(device).allocated_bytes
    local value, examples
    if collection == "scope" then
        value, examples = sm.memory.scope(train_update, update)
    else
        value, examples = train_update(update)
    end
    completed = update
    print(("UPDATE %d %s %a"):format(update, examples, value))
    local after = sm.memory.stats(device)
    print(("MEMORY update=%d before_bytes=%d after_bytes=%d peak_allocated_bytes=%d")
        :format(update, before, after.allocated_bytes, after.peak_allocated_bytes))
end
synchronize()
local elapsed = now() - started
local stats = sm.memory.stats(device)
local active = batch * (stop - first + 1)
print(("STAGE4 pretrained_context_extension_train device=%s arm=%s seed=%d suite=%s context=%d first=%d completed=%d "
    .. "scheduled_updates=%d dataset_identity=%s config_identity=%s input_tokens=%d active_targets=%d elapsed_ms=%.3f "
    .. "input_tokens_per_second=%.3f active_targets_per_second=%.3f peak_allocated_bytes=%d peak_reserved_bytes=%s "
    .. "batch=%d microbatch=%d collection=%s remat=%s attention_regions=%d initial_weights=%s evaluation_contexts=%s")
    :format(device, arm, seed, suite, context, first, completed, updates, data.identity, config_identity, active * context, active,
        elapsed, 1000 * active * context / elapsed, 1000 * active / elapsed,
        stats.peak_allocated_bytes, stats.peak_reserved_bytes or "unavailable",
        batch, microbatch, collection, remat, remat_report.attention or 0, initial_weights or "unverified", evaluation_ids))
sm.checkpoint.save(output, components)
print(("STAGE4 pretrained_context_extension_checkpoint arm=%s seed=%d context=%d dataset_identity=%s source=%s output=%s")
    :format(arm, seed, context, data.identity, previous_checkpoint, inputs.sha256(output)))

if completed == updates then
    for _, result in ipairs(workload.evaluate(model, data, device, evaluation_lengths)) do
        print(("STAGE4 pretrained_context_extension_eval arm=%s seed=%d context=%d trials=%d correct=%d "
            .. "erased_correct=%d mean_correct_logprob_gain=%.9g loss=%.9g erased_loss=%.9g dataset_identity=%s")
            :format(arm, seed, result.context, result.trials, result.correct, result.erased_correct,
                result.mean_correct_logprob_gain, result.loss, result.erased_loss, data.identity))
    end
end
