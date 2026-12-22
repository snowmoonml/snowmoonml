-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local speech = require("examples.asr.librispeech_data")
local model = require("examples.asr.asr_model")
local weights = require("examples.asr.asr_checkpoint")
local checkpoint = require("examples.training_checkpoint")
local metrics = require("examples.asr.metrics")

local cache, source, project = assert(arg[1]), assert(arg[2]), assert(arg[3])
local dataset = speech.open(cache, "cpu")
assert(dataset.count == 2620, "expected the official test-clean split")
local network = model(speech.bands, speech.classes, "cpu")
weights.load(project .. "/asr.weights", network:parameters())

local function quote(value)
    return "'" .. value:gsub("'", "'\\''") .. "'"
end

local review = {}
for _, fraction in ipairs({ 0.1, 0.3, 0.5, 0.7, 0.9 }) do
    review[math.ceil(dataset.count * fraction)] = true
end
local total, samples, maximum = metrics.new(), 0, 0
io.stdout:setvbuf("line")
checkpoint.with_file(project .. "/transcripts.tsv", "w", function(manifest)
    sm.no_grad(function()
        for features, targets, input_lengths, records in dataset.batches(8) do
            local logits, encoded = network(features, input_lengths)
            metrics.add(total, logits, encoded, targets, records, nil, function(position, row, record, hypothesis, blanks, frames)
                if not review[position] then return end
                local speaker, chapter = assert(record.id:match("^(%d+)%-(%d+)%-%d+$"))
                local flac = table.concat({ source, speaker, chapter, record.id .. ".flac" }, "/")
                local wav = project .. "/clips/" .. record.id .. ".wav"
                assert(os.execute("ffmpeg -nostdin -v error -y -i " .. quote(flac)
                    .. " -map 0:a:0 -c:a pcm_s16le " .. quote(wav)) == 0, "could not render WAV for " .. record.id)
                local raw, length = speech.wav_input(wav, "cpu")
                assert(length == input_lengths[row], "WAV feature frame count differs")
                local cached = features:select(1, row):slice(1, 1, length)
                assert((raw:reshape({ length, speech.bands }) - cached):abs():max():get() == 0, "WAV features differ from cache")
                local replay, replay_lengths = network(raw, { length })
                assert(replay_lengths[1] == frames, "WAV encoder frame count differs")
                local expected = logits:select(1, row):slice(1, 1, frames)
                local error = (replay:reshape({ frames, speech.classes }) - expected):abs():max():get()
                assert(error <= 1e-4, ("WAV logits differ for %s by %.8g"):format(record.id, error))
                maximum = math.max(maximum, error)
                local decoded, counts = sm.nn.ctc_decode(replay, replay_lengths, speech.blank, true)
                assert(speech.text(decoded[1]) == hypothesis and counts[1] == blanks, "WAV transcript differs from batch")
                assert(manifest:write(("%s\t%s\t%s\t%d\t%d\n"):format(record.id, record.text, hypothesis, blanks, frames)))
                print(("WAV | %s | reference %q | hypothesis %q | %d/%d blank frames")
                    :format(record.id, record.text, hypothesis, blanks, frames))
                samples = samples + 1
            end)
        end
    end)
end)
dataset.close()
assert(total.utterances == dataset.count and samples == 5)
print(("LibriSpeech test-clean | %s | %d utterances"):format(metrics.summary(total), total.utterances))
print(("PASS %d raw WAV replays with exact cached features and transcripts | maximum logit error %.8g"):format(samples, maximum))
