-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local speech = require("examples.asr.librispeech_data")
local acoustic_model = require("examples.asr.asr_model")
local checkpoint = require("examples.asr.asr_checkpoint")
local tensor = require("snowmoon.core.tensor")

local cache, weights = assert(arg[1]), assert(arg[2])
local device = arg[3] or "cpu"
assert(device == "cpu" or device == "cuda", "expected cpu or cuda")
local model = acoustic_model(speech.bands, speech.classes, device)
checkpoint.load(weights, model:parameters())

local function predictions(batch_size)
    local dataset = speech.open(cache, device)
    local batches = dataset.batches(batch_size)
    local cursor, count, padding = 0, 0, 0
    local records, host, lengths, decoded, blanks
    local function next_utterance()
        if not records or cursor == #records then
            local features, _, input_lengths, batch = batches()
            if not features then return end
            local logits, encoded = model(features, input_lengths)
            host, lengths = logits:to("cpu"), encoded
            decoded, blanks = sm.nn.ctc_decode(host, lengths, speech.blank, true)
            count = count + #batch
            local time = host:shape()[2]
            for _, length in ipairs(lengths) do padding = padding + time - length end
            records, cursor = batch, 0
        end
        cursor = cursor + 1
        local length = lengths[cursor]
        local output = tensor.state(host)
        local first = output.offset + (cursor - 1) * output.strides[1]
        return records[cursor].id, length, speech.text(decoded[cursor]), blanks[cursor], output.buffer.data + first
    end
    local function finish()
        dataset.close()
        assert(count == dataset.count, "not all utterances were evaluated")
        return padding
    end
    return next_utterance, finish, dataset.count
end

local function compare(batch_size)
    local reference, close_reference, count = predictions(8)
    local candidate, close_candidate, candidate_count = predictions(batch_size)
    assert(count == candidate_count)
    local maximum, largest, errors, blank_errors = 0, "none", 0, 0
    for _ = 1, count do
        local id, frames, text, blanks, expected = reference()
        local actual_id, actual_frames, actual_text, actual_blanks, actual = candidate()
        assert(id == actual_id and frames == actual_frames, "batching changed the recording order or encoded length")
        if text ~= actual_text then errors = errors + 1 end
        if blanks ~= actual_blanks then blank_errors = blank_errors + 1 end
        for i = 0, frames * speech.classes - 1 do
            local delta = math.abs(actual[i] - expected[i])
            assert(delta < math.huge, "non-finite logits for " .. id)
            if delta > maximum then maximum, largest = delta, id end
        end
    end
    local reference_padding, candidate_padding = close_reference(), close_candidate()
    print(("%s batch 8 vs %d | %d utterances | %d vs %d padding frames | %d transcript changes | %d blank-count changes | max logit error %.8g (%s)")
        :format(device, batch_size, count, reference_padding, candidate_padding, errors, blank_errors, maximum, largest))
    assert(errors == 0 and blank_errors == 0 and maximum <= 1e-4, "inference changed with batch size")
end

io.stdout:setvbuf("line")
sm.no_grad(compare, 1)
sm.no_grad(compare, 16)
