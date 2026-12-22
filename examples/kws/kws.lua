-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cli = require("examples.cli")("kws", [[
Usage: luajit examples/kws/kws.lua [options]

Train a Speech Commands classifier using a prepared feature cache.

  --data PATH                    Feature cache (default: build/speech-commands/features-v1)
  --device cpu|cuda               Training device (default: cpu)
  --steps N                      Optimizer updates (default: 1)
  --eval-split validation|test    Split to score (default: validation)
  --checkpoint PATH              Save model weights to this file
  --logits-out PATH              Save evaluation logits as little-endian float32
  -h, --help                     Show this help and exit
]], { "data", "steps", "device", "eval-split", "checkpoint", "logits-out" })

local options, positional = cli.read(arg)
local root = options.data or "build/speech-commands/features-v1"
local steps = cli.integer(options, "steps", positional and 128 or 1)
local device = cli.device(options.device, "cpu")
local split = options["eval-split"] or "validation"
if split ~= "validation" and split ~= "test" then cli.fail("--eval-split must be validation or test") end
local checkpoint_path, logits_path = options.checkpoint, options["logits-out"]
if logits_path and logits_path == checkpoint_path then cli.fail("--logits-out needs a separate path") end

local sm = require("snowmoon")
local speech = require("examples.kws.speech_commands")
local model = require("examples.kws.kws_model")
local prediction = require("examples.kws.prediction")

local class_count, batch_size = #speech.classes, 32
local train = speech.open(root, "train", device)
local evaluation = speech.open(root, split, device)
if split == "test" then assert(evaluation.count == 4890, "expected all 4,890 official test clips") end
local network = model(speech.bands, class_count, device)
local parameters = network:parameters()
local optimizer = sm.optim.AdamW(parameters, { lr = 0.001 })
local next_batch = train.sample(batch_size, 9137)
local parameter_count = 0
for _, parameter in ipairs(parameters) do parameter_count = parameter_count + parameter:numel() end

io.stdout:setvbuf("line")
print(("Speech Commands v0.02 | %s | %d parameters | %d train / %d %s clips")
    :format(device, parameter_count, train.count, evaluation.count, split))
local interval = math.max(1, math.min(100, math.ceil(steps / 4)))
local start, total_loss, batches = os.time(), 0, 0
for step = 1, steps do
    local inputs, targets = next_batch()
    optimizer:zero_grad()
    local loss = sm.nn.cross_entropy(network(inputs), targets)
    local value = loss:get()
    assert(value >= 0 and value < math.huge, "training loss became non-finite")
    loss:backward()
    optimizer:step()

    total_loss, batches = total_loss + value, batches + 1
    if step % interval == 0 or step == steps then
        print(("Step %d/%d | mean train loss %.4f | %ds elapsed")
            :format(step, steps, total_loss / batches, os.difftime(os.time(), start)))
        total_loss, batches = 0, 0
    end
end
train.close()

if checkpoint_path then
    local checkpoint = require("examples.training_checkpoint")
    checkpoint.save(checkpoint_path, parameters, nil, steps)
    network = model(speech.bands, class_count, device)
    assert(checkpoint.load(checkpoint_path, network:parameters()) == steps)
end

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
    local checkpoint = require("examples.training_checkpoint")
    assert(ffi.abi("le"), "expected a little-endian logits snapshot")
    checkpoint.with_file(logits_path, "wb", function(file)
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
