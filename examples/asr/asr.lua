-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local speech = require("examples.asr.librispeech_data")
local acoustic_model = require("examples.asr.asr_model")
local checkpoint = require("examples.asr.asr_checkpoint")
local metrics = require("examples.asr.metrics")

local action, training_path, destination = arg[1], arg[2], arg[3]
local device = (action == "overfit" and arg[4] or arg[5]) or "cpu"
assert(action == "train" or action == "evaluate" or action == "diagnose" or action == "overfit",
    "expected train, evaluate, diagnose, or overfit")
assert(training_path, "expected a training feature cache")
assert(action == "overfit" or destination, "expected a checkpoint path")
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")
local training = speech.open(training_path, device)
local model = acoustic_model(speech.bands, speech.classes, device)
local parameters = model:parameters()
local batch_size = 8

io.stdout:setvbuf("line")
local function update(optimizer, features, targets, lengths)
    optimizer:zero_grad()
    local logits, output_lengths = model(features, lengths)
    local loss = sm.nn.ctc_loss(logits, targets, output_lengths, speech.blank)
    local value = loss:get()
    assert(value >= 0 and value < math.huge, "speech training loss became non-finite")
    loss:backward()
    optimizer:step()
    return value
end

local function held_out(path)
    local dataset = speech.open(path, device)
    for speaker in pairs(dataset.speakers) do
        assert(not training.speakers[speaker], "LibriSpeech training and evaluation speakers overlap")
    end
    return dataset
end

local function measure(dataset, preview, include_loss)
    local total, loss = metrics.new(), 0
    sm.no_grad(function()
        for features, targets, lengths, records in dataset.batches(batch_size) do
            local logits, output_lengths = model(features, lengths)
            metrics.add(total, logits, output_lengths, targets, records, preview)
            if include_loss then
                loss = loss + #records * sm.nn.ctc_loss(logits, targets, output_lengths, speech.blank):get()
            end
        end
    end)
    assert(total.utterances == dataset.count and total.words > 0, "invalid LibriSpeech evaluation counts")
    return total, loss / total.utterances
end

local function train(steps)
    assert(steps and steps >= 1 and steps % 1 == 0, "steps must be a positive integer")
    local optimizer = sm.optim.AdamW(parameters, { lr = 0.001 })
    local start_step = 0
    if arg[6] and arg[6] ~= "" then start_step = checkpoint.load(arg[6], parameters, optimizer) end
    assert(start_step < steps, "checkpoint is already at or beyond the requested step count")
    local per_epoch = math.ceil(training.count / batch_size)
    local step, epoch = start_step, math.floor(start_step / per_epoch)
    local skip, recent, count = start_step % per_epoch, 0, 0
    local start = os.time()
    local validation_path = arg[7]
    local validation = validation_path and validation_path ~= "" and held_out(validation_path) or nil
    local function report_validation()
        local total, loss = measure(validation, nil, true)
        print(("Validation %d/%d | CTC %.4f | %s"):format(step, steps, loss, metrics.summary(total)))
    end
    print(("LibriSpeech CTC | %s | %d training utterances | %d steps"):format(device, training.count, steps))
    if validation then report_validation() end
    while step < steps do
        epoch = epoch + 1
        for features, targets, lengths in training.batches(batch_size, 10213 + epoch, skip) do
            local value = update(optimizer, features, targets, lengths)
            step, recent, count = step + 1, recent + value, count + 1
            if step % 50 == 0 or step == steps then
                print(("Step %d/%d | mean CTC loss %.4f | %ds elapsed")
                    :format(step, steps, recent / count, os.difftime(os.time(), start)))
                recent, count = 0, 0
            end
            if step % 128 == 0 and step < steps then
                if validation then report_validation() end
                checkpoint.save(destination, parameters, optimizer, step)
            end
            if step == steps then break end
        end
        skip = 0
    end
    if validation then
        report_validation()
        validation.close()
    end
    checkpoint.save(destination, parameters, optimizer, step)
    print("Saved speech checkpoint to " .. destination)
end

local function evaluate(path)
    local testing = held_out(assert(path, "expected test-clean feature cache"))
    assert(testing.count == 2620, "expected all 2,620 official LibriSpeech test-clean utterances")
    checkpoint.load(destination, parameters)
    local start = os.time()
    print("Evaluating all 2,620 LibriSpeech test-clean utterances")
    local scores = measure(testing, metrics.preview(testing.count), false)
    testing.close()
    print(("LibriSpeech test-clean | %s | %d utterances | %ds elapsed")
        :format(metrics.summary(scores), scores.utterances, os.difftime(os.time(), start)))
end

local function diagnose(path)
    assert(path and path ~= "", "expected a development feature cache")
    local validation = held_out(path)
    local initial, initial_loss = measure(validation, nil, true)
    print(("Untrained development | CTC %.4f | %s"):format(initial_loss, metrics.summary(initial)))
    local step = checkpoint.load(destination, parameters)
    local trained, trained_loss = measure(validation, metrics.preview(validation.count), true)
    print(("Checkpoint step %d development | CTC %.4f | %s"):format(step, trained_loss, metrics.summary(trained)))
    validation.close()
end

local function overfit(steps)
    assert(steps and steps >= 1 and steps % 1 == 0, "steps must be a positive integer")
    local optimizer = sm.optim.AdamW(parameters, { lr = 0.001 })
    local features, targets, lengths, records = training.batches(10, 10214)()
    assert(#records == 10, "expected ten utterances in the diagnostic batch")
    print(("LibriSpeech fixed batch | %d utterances | seed 10214 | %s"):format(#records, device))
    local examples = metrics.preview(#records)
    local function report(step, preview)
        local logits, output_lengths = model(features, lengths)
        local loss = sm.nn.ctc_loss(logits, targets, output_lengths, speech.blank):get()
        local total = metrics.new()
        metrics.add(total, logits, output_lengths, targets, records, preview)
        print(("Step %d | CTC %.6f | %s"):format(step, loss, metrics.summary(total)))
        return total, logits, output_lengths
    end
    sm.no_grad(report, 0, examples)
    for step = 1, steps do
        update(optimizer, features, targets, lengths)
        if step % 50 == 0 or step == steps then
            local total, logits, output_lengths = sm.no_grad(report, step)
            if (total.word_errors == 0 and total.char_errors == 0) or step == steps then
                metrics.add(metrics.new(), logits, output_lengths, targets, records, examples)
                break
            end
        end
    end
end

if action == "train" then
    train(tonumber(arg[4] or "512"))
elseif action == "evaluate" then
    evaluate(arg[4])
elseif action == "diagnose" then
    diagnose(arg[4])
else
    overfit(tonumber(arg[3] or "600"))
end
training.close()
