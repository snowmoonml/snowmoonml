-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local acoustic_model = require("examples.asr.asr_model")
local checkpoint = require("examples.asr.asr_checkpoint")
local metrics = require("examples.asr.metrics")
local replay = require("benchmarks.replay")
local speech = require("examples.asr.librispeech_data")
local tensor = require("snowmoon.core.tensor")

ffi.cdef[[
const char *asr_reference_error(void);
void *asr_reference_create(const float *const *, const float *const *, const float *const *, int64_t);
void asr_reference_destroy(void *);
double asr_reference_batch(void *, const float *, int64_t, int64_t, const int64_t *, const int64_t *,
    int64_t, const int64_t *, float *, size_t, bool);
]]

local library, train_path, dev_path, report_path, steps, resume_path, timings_path = unpack(arg)
steps = tonumber(steps)
local interval = 8
assert(steps and steps > 0 and steps % interval == 0, "steps must be a positive multiple of eight")
local reference = ffi.load(assert(library))
local training, validation = speech.open(assert(train_path), "cpu"), speech.open(assert(dev_path), "cpu")
for speaker in pairs(validation.speakers) do
    assert(not training.speakers[speaker], "training and validation speakers overlap")
end

local model = acoustic_model(speech.bands, speech.classes, "cpu")
local parameters = model:parameters()
local optimizer = sm.optim.AdamW(parameters, { lr = 0.001 })
local start = resume_path and resume_path ~= "" and checkpoint.load(resume_path, parameters, optimizer) or 0
local initial = optimizer:state_dict().states

local function data(value)
    local storage = tensor.state(value)
    return storage.buffer.data + storage.offset
end

local function create_reference()
    local count = #parameters
    local shapes = { "64,25,40", "64", "64,64", "64", "64,64", "64", "29,64", "29" }
    assert(count == #shapes, "unexpected reference parameter count")
    local weights = ffi.new("const float *[?]", count)
    local first = ffi.new("const float *[?]", count)
    local second = ffi.new("const float *[?]", count)
    for i, parameter in ipairs(parameters) do
        assert(table.concat(parameter:shape(), ",") == shapes[i], "unexpected reference parameter shape")
        weights[i - 1] = data(parameter)
        if start > 0 then
            assert(initial[i].step == start, "optimizer moments must match the checkpoint update")
            first[i - 1], second[i - 1] = data(initial[i].first), data(initial[i].second)
        end
    end
    local value = reference.asr_reference_create(weights, first, second, start)
    assert(value ~= nil, ffi.string(reference.asr_reference_error()))
    return ffi.gc(value, reference.asr_reference_destroy)
end

local comparison = create_reference()

local function torch_batch(features, targets, lengths, output, train)
    local batch, time, bands = unpack(features:shape())
    assert(batch == #targets and batch == #lengths and bands == 40, "unexpected reference input shape")
    local labels, counts = {}, {}
    for i, target in ipairs(targets) do
        counts[i] = #target
        for _, label in ipairs(target) do labels[#labels + 1] = label - 1 end
    end
    local value = reference.asr_reference_batch(comparison, data(features), batch, time,
        ffi.new("int64_t[?]", batch, lengths), ffi.new("int64_t[?]", #labels, labels), #labels,
        ffi.new("int64_t[?]", batch, counts), output and data(output), output and output:numel() or 0, train)
    assert(value == value, ffi.string(reference.asr_reference_error()))
    return value
end

local function snowmoon_update(features, targets, lengths)
    optimizer:zero_grad()
    local logits, encoded = model(features, lengths)
    local loss = sm.nn.ctc_loss(logits, targets, encoded, speech.blank)
    local value = loss:get()
    loss:backward()
    optimizer:step()
    return value
end

local function torch_update(features, targets, lengths)
    return torch_batch(features, targets, lengths, nil, true)
end

local timings, milliseconds
if timings_path then
    assert(timings_path ~= report_path, "timings and validation need distinct report paths")
    timings = assert(io.open(timings_path, "w"))
    milliseconds = require("benchmarks.clock")
    assert(timings:write("update\tutterances\tencoded_frames\tsnowmoon_ms\tlibtorch_ms\n"))
end

local function timed(update, ...)
    if not milliseconds then return update(...) end
    local begin = milliseconds()
    local loss = update(...)
    return loss, milliseconds() - begin
end

local report = assert(io.open(assert(report_path), "w"))
assert(report:write("update\tsnowmoon_ctc\tlibtorch_ctc\tsnowmoon_wer\tlibtorch_wer\tsnowmoon_cer\tlibtorch_cer"
    .. "\tsnowmoon_chars\tlibtorch_chars\treference_chars\tsnowmoon_blank\tlibtorch_blank\n"))
local batch_size = 8

local function check_initial_logits(update, logits, paired, records)
    local _, frames, classes = unpack(logits:shape())
    local actual, expected = data(logits), data(paired)
    local worst, maximum = 0, 0
    for i = 0, logits:numel() - 1 do
        local difference = math.abs(actual[i] - expected[i])
        if not (difference < math.huge) then
            worst, maximum = i, difference
            break
        end
        if difference > maximum then worst, maximum = i, difference end
    end
    local tolerance = 2e-4
    if not (maximum < tolerance) then
        local utterance = math.floor(worst / (frames * classes)) + 1
        local frame = math.floor(worst / classes) % frames + 1
        local class = worst % classes + 1
        replay.fail("LibriSpeech CPU", ("validation update %d | logits | %s frame %d, class %d"
            .. " | expected %.9g, got %.9g | absolute error %.8g (limit %.8g)")
            :format(update, records[utterance].id, frame, class, expected[worst], actual[worst], maximum, tolerance))
    end
    return maximum
end

local function validation_row(update)
    local snowmoon, torch = metrics.new(), metrics.new()
    local snowmoon_loss, torch_loss, logit_error = 0, 0, 0
    for features, targets, lengths, records in validation.batches(batch_size) do
        local logits, encoded = model(features, lengths)
        local paired = tensor.empty(logits:shape(), "cpu", "float32")
        snowmoon_loss = snowmoon_loss + #records * sm.nn.ctc_loss(logits, targets, encoded, speech.blank):get()
        torch_loss = torch_loss + #records * torch_batch(features, targets, lengths, paired, false)
        local difference = update == start and check_initial_logits(update, logits, paired, records)
            or (logits - paired):abs():max():get()
        logit_error = math.max(logit_error, difference)
        metrics.add(snowmoon, logits, encoded, targets, records)
        metrics.add(torch, paired, encoded, targets, records)
    end
    local count = validation.count
    assert(snowmoon.utterances == count and torch.utterances == count)
    snowmoon_loss, torch_loss = snowmoon_loss / count, torch_loss / count
    local snowmoon_cer = 100 * snowmoon.char_errors / snowmoon.characters
    local torch_cer = 100 * torch.char_errors / torch.characters
    print(("Validation %d | CTC %.8f / %.8f | CER %.3f%% / %.3f%% | max logit difference %.6g")
        :format(update, snowmoon_loss, torch_loss, snowmoon_cer, torch_cer, logit_error))
    if not (math.abs(snowmoon_loss - torch_loss) <= 0.01 and math.abs(snowmoon_cer - torch_cer) <= 1) then
        replay.fail("LibriSpeech CPU", ("validation update %d | CTC expected %.9g, got %.9g (absolute limit 0.01)"
            .. " | CER expected %.6g%%, got %.6g%% (absolute limit 1 percentage point)")
            :format(update, torch_loss, snowmoon_loss, torch_cer, snowmoon_cer))
    end
    assert(report:write(("%d\t%.9f\t%.9f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\n")
        :format(update, snowmoon_loss, torch_loss, 100 * snowmoon.word_errors / snowmoon.words,
            100 * torch.word_errors / torch.words, snowmoon_cer, torch_cer,
            snowmoon.decoded_characters / count, torch.decoded_characters / count, snowmoon.characters / count,
            100 * snowmoon.blanks / snowmoon.frames, 100 * torch.blanks / torch.frames)))
    assert(report:flush())
end

io.stdout:setvbuf("line")
print(("Matched CPU speech replay | %d train | %d validation | checkpoint step %d | %d updates")
    :format(training.count, validation.count, start, steps))
sm.no_grad(validation_row, start)
local per_epoch = math.ceil(training.count / batch_size)
local epoch, skip = math.floor(start / per_epoch), start % per_epoch
local batches = training.batches(batch_size, 10214 + epoch, skip)
local maximum = 0
for offset = 1, steps do
    local features, targets, lengths = batches()
    if not features then
        epoch = epoch + 1
        batches = training.batches(batch_size, 10214 + epoch)
        features, targets, lengths = batches()
    end
    local value, paired, snowmoon_ms, torch_ms
    if offset % 2 == 0 then
        paired, torch_ms = timed(torch_update, features, targets, lengths)
        value, snowmoon_ms = timed(snowmoon_update, features, targets, lengths)
    else
        value, snowmoon_ms = timed(snowmoon_update, features, targets, lengths)
        paired, torch_ms = timed(torch_update, features, targets, lengths)
    end
    if timings then
        local encoded = 0
        for _, length in ipairs(lengths) do encoded = encoded + math.ceil(length / 2) end
        assert(timings:write(("%d\t%d\t%d\t%.6f\t%.6f\n"):format(start + offset, #targets, encoded, snowmoon_ms, torch_ms)))
    end
    local delta = math.abs(value - paired)
    maximum = math.max(maximum, delta)
    print(("Update %d | CTC %.8f / %.8f | abs difference %.6g"):format(start + offset, value, paired, delta))
    if not (delta <= 0.025) then
        replay.fail("LibriSpeech CPU", ("update %d | training CTC | expected %.9g, got %.9g"
            .. " | absolute error %.8g (limit 0.025)"):format(start + offset, paired, value, delta))
    end
    if offset % interval == 0 then sm.no_grad(validation_row, start + offset) end
end
training.close()
validation.close()
assert(report:close())
if timings then assert(timings:close()) end
print(("PASS matched speech training | maximum training CTC difference %.6g"):format(maximum))
