-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local speech = require("examples.asr.librispeech_data")
local model = require("examples.asr.asr_model")
local metrics = require("examples.asr.metrics")

assert(#arg == 5, "Usage: luajit benchmarks/asr/learning_rate.lua TRAIN_CACHE DEV_CACHE DEVICE UPDATES LR")
local device, steps, rate = arg[3], tonumber(arg[4]), tonumber(arg[5])
assert(device == "cpu" or device == "cuda")
assert(steps and steps > 0 and steps % 32 == 0 and rate and rate > 0 and rate < math.huge)
io.stdout:setvbuf("line")
local train, dev = speech.open(arg[1], device), speech.open(arg[2], device)
local speakers = 0
for speaker in pairs(dev.speakers) do
    assert(not train.speakers[speaker], "training and development speakers overlap")
    speakers = speakers + 1
end
local network = model(speech.bands, speech.classes, device)
local optimizer = sm.optim.AdamW(network:parameters(), { lr = rate })
local batch_size = 8
print(("ASR learning-rate comparison | %s | LR %.8g | %d train / %d development utterances | %d development speakers")
    :format(device, rate, train.count, dev.count, speakers))

local function evaluate(step)
    network:eval()
    local stats, loss = metrics.new(), 0
    sm.no_grad(function()
        for features, targets, lengths, records in dev.batches(batch_size) do
            local logits, frames = network(features, lengths)
            loss = loss + #records * sm.nn.ctc_loss(logits, targets, frames, speech.blank):get()
            metrics.add(stats, logits, frames, targets, records)
        end
    end)
    network:train()
    assert(stats.utterances == dev.count)
    print(("Validation %d | CTC %.6f | %s"):format(step, loss / stats.utterances, metrics.summary(stats)))
end

local step, epoch, seen, active = 0, 0, 0, 0
evaluate(0)
while step < steps do
    epoch = epoch + 1
    for features, targets, lengths in train.batches(batch_size, 10213 + epoch) do
        optimizer:zero_grad()
        local logits, frames = network(features, lengths)
        local loss = sm.nn.ctc_loss(logits, targets, frames, speech.blank)
        local value = loss:get()
        assert(value >= 0 and value < math.huge, "invalid training CTC loss")
        loss:backward()
        optimizer:step()
        for _, target in ipairs(targets) do active = active + #target end
        step, seen = step + 1, seen + #targets
        if step % 32 == 0 then evaluate(step) end
        if step == steps then break end
    end
end
train.close()
dev.close()
print(("PASS ASR learning-rate probe | updates %d | examples %d | active characters %d"):format(step, seen, active))
