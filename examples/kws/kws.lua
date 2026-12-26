-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cli = require("examples.cli")("kws", [[
Usage: luajit examples/kws/kws.lua [options]

Train a Speech Commands classifier using a prepared feature cache.

  --data PATH                    Feature cache (default: build/speech-commands/features-v1)
  --device cpu|cuda               Training device (default: cpu)
  --steps N                      Optimizer updates (default: 1)
  --eval-split validation|test    Split to score (default: validation)
  --train-only                   Save a training boundary without evaluation
  --checkpoint PATH              Save named model+optimizer+training state to this file
  --resume PATH                  Resume named state or published legacy weights
  --overwrite                    Replace an existing --checkpoint path
  --logits-out PATH              Save evaluation logits as little-endian float32
  -h, --help                     Show this help and exit
]], { "data", "steps", "device", "eval-split", "checkpoint", "resume", "logits-out" },
    nil, { overwrite = true, ["train-only"] = true })

local options, positional = cli.read(arg)
local root = options.data or "build/speech-commands/features-v1"
local steps = cli.integer(options, "steps", positional and 128 or 1)
local device = cli.device(options.device, "cpu")
local split = options["eval-split"] or "validation"
if split ~= "validation" and split ~= "test" then cli.fail("--eval-split must be validation or test") end
local checkpoint_path, resume_path, logits_path =
    options.checkpoint, options.resume, options["logits-out"]
if options["train-only"] and (logits_path or not checkpoint_path) then
    cli.fail("--train-only requires --checkpoint and excludes --logits-out")
end

local sm = require("snowmoon")
local speech = require("examples.kws.speech_commands")
local model = require("examples.kws.kws_model")
local prediction = require("examples.kws.prediction")
local kws_checkpoint = require("examples.kws.kws_checkpoint")
local files = require("snowmoon.core.checkpoint_file")
local snapshot = require("examples.kws.logits_snapshot")

if checkpoint_path then checkpoint_path = files.destination(checkpoint_path) end
if resume_path then resume_path = files.destination(resume_path) end
if logits_path then
    logits_path = files.destination(logits_path)
    for _, output in ipairs({ logits_path, logits_path .. ".json" }) do
        if output == checkpoint_path or output == resume_path then cli.fail("--logits-out needs separate paths") end
    end
end
if resume_path and resume_path == checkpoint_path and not options.overwrite then
    cli.fail("--checkpoint needs --overwrite when resuming from the same path")
end

if resume_path and not files.exists(resume_path) then
    cli.fail("--resume checkpoint does not exist: " .. resume_path)
end

local class_count, batch_size, seed, learning_rate = #speech.classes, 32, 9137, 0.001
local train = speech.open(root, "train", device)
local evaluation
if not options["train-only"] then
    evaluation = speech.open(root, split, device)
    if split == "test" then assert(evaluation.count == 4890, "expected all 4,890 official test clips") end
end
local network = model(speech.bands, class_count, device)
local parameters = network:parameters()
local optimizer = sm.optim.AdamW(parameters, { lr = learning_rate })
local state = {
    format = 1, step = 0, seed = seed, batch_size = batch_size, lr = learning_rate,
    data_identity = train.identity, sampler_version = 1, sampler_state = seed,
}
local next_batch, get_sampler_state, set_sampler_state = train.sample(batch_size, seed)
if resume_path then
    local loaded, format = kws_checkpoint.load(resume_path, network, optimizer, function(saved)
        assert(saved.data_identity == train.identity, "KWS checkpoint training data identity mismatch")
        assert(saved.seed == state.seed and saved.batch_size == state.batch_size
            and saved.lr == state.lr, "KWS checkpoint training settings do not match current options")
    end)
    if format == "named" then
        state = loaded
        assert(state.data_identity == train.identity, "KWS checkpoint training data identity mismatch")
        assert(state.seed == seed and state.batch_size == batch_size and state.lr == learning_rate,
            "KWS checkpoint training settings do not match current options")
    else
        state.step = loaded.step
        state.sampler_state = train.sampler_state(seed, batch_size, state.step)
    end
    set_sampler_state(state.sampler_state)
end
assert(state.step <= steps, "checkpoint is already beyond the requested step count")
local parameter_count = 0
for _, parameter in ipairs(parameters) do parameter_count = parameter_count + parameter:numel() end

io.stdout:setvbuf("line")
print(("Speech Commands v0.02 | %s | %d parameters | %d train clips | feature %s")
    :format(device, parameter_count, train.count, train.identity))
local interval = math.max(1, math.min(100, math.ceil(steps / 4)))
local start, total_loss, batches = os.time(), 0, 0
for step = state.step + 1, steps do
    local inputs, targets = next_batch()
    optimizer:zero_grad()
    local loss = sm.nn.cross_entropy(network(inputs), targets)
    local value = loss:get()
    assert(value >= 0 and value < math.huge, "training loss became non-finite")
    loss:backward()
    optimizer:step()
    state.step = step
    state.sampler_state = get_sampler_state()
    sm.no_grad(function() network.completed_updates:set_(step) end)

    total_loss, batches = total_loss + value, batches + 1
    if step % interval == 0 or step == steps then
        print(("Step %d/%d | mean train loss %.4f | %ds elapsed")
            :format(step, steps, total_loss / batches, os.difftime(os.time(), start)))
        total_loss, batches = 0, 0
    end
end
train.close()

if checkpoint_path then
    kws_checkpoint.save(checkpoint_path, network, optimizer, state, { overwrite = options.overwrite == true })
    local restored = model(speech.bands, class_count, device)
    local restored_optimizer = sm.optim.AdamW(restored:parameters(), { lr = learning_rate })
    local restored_state = kws_checkpoint.load(checkpoint_path, restored, restored_optimizer)
    assert(restored_state.step == state.step, "KWS checkpoint step mismatch after save")
    network = restored
end

if not evaluation then return end

local correct, by_class = 0, {}
for class = 1, class_count do by_class[class] = 0 end
print(("Evaluating all %d %s clips"):format(evaluation.count, split))
local function evaluate(write_logits)
    for inputs, _, labels in evaluation.iterate(batch_size) do
        local logits = network(inputs):to("cpu")
        if write_logits then write_logits(logits) end
        for row, label in ipairs(labels) do
            if prediction.top1(logits, row, class_count) == label then
                correct = correct + 1
                by_class[label] = by_class[label] + 1
            end
        end
    end
end
if logits_path then
    local ffi = require("ffi")
    local tensor = require("snowmoon.core.tensor")
    assert(ffi.abi("le"), "expected a little-endian logits snapshot")
    snapshot.write(logits_path, {
        engine_version = sm.version,
        model_identity = kws_checkpoint.model_identity(network),
        split = split,
        feature_identity = evaluation.identity,
        classes = speech.classes,
        class_count = class_count,
        clip_count = evaluation.count,
        batch_size = batch_size,
        steps = state.step,
    }, function(file)
        sm.no_grad(evaluate, function(logits)
            local state = tensor.state(logits)
            assert(file:write(ffi.string(state.buffer.data + state.offset, state.count * ffi.sizeof("float"))))
        end)
    end)
else
    sm.no_grad(evaluate)
end
evaluation.close()
local macro = 0
for class, hits in ipairs(by_class) do
    local count = evaluation.counts[class]
    print(("%-10s %4d/%-4d %6.2f%%"):format(speech.classes[class], hits, count, 100 * hits / count))
    macro = macro + hits / count
end
print(("%s top-1 %.2f%% (%d/%d) | mean per-class %.2f%% | %ds elapsed")
    :format(split, 100 * correct / evaluation.count, correct, evaluation.count, 100 * macro / class_count,
        os.difftime(os.time(), start)))
