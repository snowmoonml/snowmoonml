local sm = require("snowmoon")
local speech = require("examples.asr.librispeech_data")

local metrics = {}

function metrics.new()
    return { word_errors = 0, words = 0, char_errors = 0, characters = 0, decoded_characters = 0,
        blanks = 0, frames = 0, empty = 0, utterances = 0 }
end

local function character_tokens(text)
    -- Numeric tokens keep normalized spaces and apostrophes in the edit distance.
    return (text:gsub(".", function(character) return character:byte() .. " " end))
end

local function blank_frames(logits, row, length, classes)
    local blanks = 0
    for frame = 1, length do
        local chosen, best = 1, logits:get(row, frame, 1)
        for class = 2, classes do
            local value = logits:get(row, frame, class)
            if value > best then chosen, best = class, value end
        end
        if chosen == speech.blank then blanks = blanks + 1 end
    end
    return blanks
end

function metrics.preview(count)
    local positions = {}
    local samples = math.min(count, 5)
    for i = 1, samples do
        positions[1 + math.floor((i - 1) * (count - 1) / math.max(1, samples - 1))] = true
    end
    return positions
end

function metrics.add(total, logits, lengths, targets, records, preview)
    if logits:device() ~= "cpu" then logits = logits:to("cpu") end
    local decoded = sm.nn.ctc_decode(logits, lengths, speech.blank)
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
        local word_errors, words = sm.data.word_errors(record.text, hypothesis)
        local char_errors, characters = sm.data.word_errors(character_tokens(record.text), character_tokens(hypothesis))
        local blanks = blank_frames(logits, index, frames, classes)
        total.word_errors, total.words = total.word_errors + word_errors, total.words + words
        total.char_errors, total.characters = total.char_errors + char_errors, total.characters + characters
        total.decoded_characters = total.decoded_characters + #hypothesis
        total.blanks, total.frames = total.blanks + blanks, total.frames + frames
        total.utterances = total.utterances + 1
        if #decoded[index] == 0 then total.empty = total.empty + 1 end
        if preview and preview[total.utterances] then
            print(("%s | reference %q | hypothesis %q | chars %d/%d | blank frames %d/%d")
                :format(record.id, record.text, hypothesis, #hypothesis, #record.text, blanks, frames))
        end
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
