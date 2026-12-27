-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local speech = require("examples.asr.librispeech_data")

local metrics = {}

function metrics.new(options)
    if options == nil then options = {} end
    assert(type(options) == "table", "ASR metrics options must be a table")
    for key in pairs(options) do
        assert(key == "decoder" or key == "beam_size", "unknown ASR metrics option: " .. tostring(key))
    end
    local decoder = options.decoder == nil and "greedy" or options.decoder
    assert(decoder == "greedy" or decoder == "beam", "ASR metrics decoder must be greedy or beam")
    local beam_size = options.beam_size == nil and 5 or options.beam_size
    assert(type(beam_size) == "number" and beam_size >= 1 and beam_size < 2^53 and beam_size % 1 == 0,
        "ASR metrics beam_size must be a positive integer")
    return { word_errors = 0, words = 0, char_errors = 0, characters = 0, decoded_characters = 0,
        blanks = 0, frames = 0, empty = 0, utterances = 0, decoder = decoder, beam_size = beam_size }
end

local function character_tokens(text)
    -- Numeric tokens keep normalized spaces and apostrophes in the edit distance.
    return (text:gsub(".", function(character) return character:byte() .. " " end))
end

function metrics.add_text(total, reference, hypothesis, blanks, frames, empty)
    local word_errors, words = sm.data.word_errors(reference, hypothesis)
    local char_errors, characters = sm.data.word_errors(character_tokens(reference), character_tokens(hypothesis))
    total.word_errors, total.words = total.word_errors + word_errors, total.words + words
    total.char_errors, total.characters = total.char_errors + char_errors, total.characters + characters
    total.decoded_characters = total.decoded_characters + #hypothesis
    total.blanks, total.frames = total.blanks + blanks, total.frames + frames
    total.utterances = total.utterances + 1
    if empty then total.empty = total.empty + 1 end
    return word_errors, words, char_errors, characters
end

function metrics.preview(count)
    local positions = {}
    local samples = math.min(count, 5)
    for i = 1, samples do
        positions[1 + math.floor((i - 1) * (count - 1) / math.max(1, samples - 1))] = true
    end
    return positions
end

function metrics.add(total, logits, lengths, targets, records, preview, inspect)
    if logits:device() ~= "cpu" then logits = logits:to("cpu") end
    local decoded, blank_counts
    if total.decoder == "beam" then
        decoded = sm.nn.ctc_beam_decode(logits, lengths, speech.blank, { beam_size = total.beam_size })
        local _, greedy_blanks = sm.nn.ctc_decode(logits, lengths, speech.blank, true)
        blank_counts = greedy_blanks
    else
        decoded, blank_counts = sm.nn.ctc_decode(logits, lengths, speech.blank, true)
    end
    local classes = logits:shape()[3]
    for index, record in ipairs(records) do
        local target = targets[index]
        local minimum = #target
        for i, token in ipairs(target) do
            assert(token >= 1 and token <= classes and token ~= speech.blank, "invalid label in " .. record.id)
            if token == target[i - 1] then minimum = minimum + 1 end
        end
        local frames = lengths[index]
        assert(frames >= minimum, "too few frames for CTC alignment in " .. record.id)
        assert(speech.text(target) == record.text, "label mapping mismatch in " .. record.id)

        local hypothesis = speech.text(decoded[index])
        local blanks = blank_counts[index]
        metrics.add_text(total, record.text, hypothesis, blanks, frames, #decoded[index] == 0)
        if preview and preview[total.utterances] then
            print(("%s | reference %q | hypothesis %q | chars %d/%d | blank frames %d/%d")
                :format(record.id, record.text, hypothesis, #hypothesis, #record.text, blanks, frames))
        end
        if inspect then inspect(total.utterances, index, record, hypothesis, blanks, frames) end
    end
end

function metrics.summary(total)
    return ("WER %.2f%% (%d/%d) | CER %.2f%% (%d/%d) | mean chars %.2f/%.2f | blank frames %.2f%% (%d/%d) | all blank %d/%d")
        :format(100 * total.word_errors / total.words, total.word_errors, total.words,
            100 * total.char_errors / total.characters, total.char_errors, total.characters,
            total.decoded_characters / total.utterances, total.characters / total.utterances,
            100 * total.blanks / total.frames, total.blanks, total.frames, total.empty, total.utterances)
end

return metrics
