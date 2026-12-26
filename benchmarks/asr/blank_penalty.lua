-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local speech = require("examples.asr.librispeech_data")
local acoustic_model = require("examples.asr.asr_model")
local checkpoint = require("examples.asr.asr_checkpoint")
local metrics = require("examples.asr.metrics")

assert(#arg == 3, "Usage: luajit benchmarks/asr/blank_penalty.lua TRAIN_CACHE DEV_CACHE CHECKPOINT")
local train, dev = speech.open(arg[1], "cpu"), speech.open(arg[2], "cpu")
local speakers = {}
for speaker in pairs(dev.speakers) do
    assert(not train.speakers[speaker], "training and development speakers overlap")
    speakers[#speakers + 1] = speaker
end
train.close()
table.sort(speakers)
assert(#speakers >= 2, "holdout selection requires at least two speakers")

local model = acoustic_model(speech.bands, speech.classes, "cpu")
local step = checkpoint.load(arg[3], model:parameters())
model:eval()
local penalties = { 0, 0.5, 1, 2, 4 }
local scores, biases = {}, {}
for i, penalty in ipairs(penalties) do
    local bias = {}
    scores[i] = {}
    for label = 1, speech.classes do bias[label] = label == speech.blank and -penalty or 0 end
    biases[i] = sm.tensor(bias)
    for _, speaker in ipairs(speakers) do scores[i][speaker] = metrics.new() end
end

sm.no_grad(function()
    for features, _, lengths, records in dev.batches(8) do
        local logits, output_lengths = model(features, lengths)
        for i, penalty in ipairs(penalties) do
            local adjusted = penalty == 0 and logits or logits + biases[i]
            local decoded, blanks = sm.nn.ctc_decode(adjusted, output_lengths, speech.blank, true)
            for row, record in ipairs(records) do
                local speaker = assert(record.id:match("^%d+"))
                metrics.add_text(scores[i][speaker], record.text, speech.text(decoded[row]),
                    blanks[row], output_lengths[row], #decoded[row] == 0)
            end
        end
    end
end)
dev.close()

local function add(total, score)
    for key, value in pairs(score) do total[key] = total[key] + value end
end

print(("ASR blank penalty probe | checkpoint %d | %d development speakers | %d utterances"):format(
    step, #speakers, dev.count))
for i, penalty in ipairs(penalties) do
    local total = metrics.new()
    for _, speaker in ipairs(speakers) do add(total, scores[i][speaker]) end
    assert(total.utterances == dev.count)
    print(("Penalty %.1f | %s"):format(penalty, metrics.summary(total)))
end

local baseline, selected = metrics.new(), metrics.new()
for _, held in ipairs(speakers) do
    local best, best_errors = 1, math.huge
    for i in ipairs(penalties) do
        local errors = 0
        for _, speaker in ipairs(speakers) do
            if speaker ~= held then errors = errors + scores[i][speaker].word_errors end
        end
        if errors < best_errors then best, best_errors = i, errors end
    end
    local greedy, alternative = scores[1][held], scores[best][held]
    add(baseline, greedy)
    add(selected, alternative)
    print(("Held-out speaker %s | penalty %.1f | greedy word errors %d | selected %d | words %d"):format(
        held, penalties[best], greedy.word_errors, alternative.word_errors, greedy.words))
end
assert(baseline.utterances == dev.count and selected.utterances == dev.count)
print("Greedy baseline | " .. metrics.summary(baseline))
print("Speaker-held-out selection | " .. metrics.summary(selected))
print("PASS speaker-held-out ASR decoder comparison")
