-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local speech = require("examples.asr.librispeech_data")
local acoustic_model = require("examples.asr.asr_model")
local checkpoint = require("examples.asr.asr_checkpoint")
local metrics = require("examples.asr.metrics")
local spec_augment = require("examples.asr.spec_augment")
local files = require("snowmoon.core.checkpoint_file")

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

local function metric_options()
    local decoder = os.getenv("SNOWMOON_ASR_DECODER")
    if decoder == nil or decoder == "" then decoder = "greedy" end
    assert(decoder == "greedy" or decoder == "beam", "SNOWMOON_ASR_DECODER must be greedy or beam")
    local raw = os.getenv("SNOWMOON_ASR_BEAM_SIZE")
    local beam_size = 5
    if raw ~= nil and raw ~= "" then
        beam_size = tonumber(raw)
        assert(beam_size and beam_size >= 1 and beam_size < 2^53 and beam_size % 1 == 0,
            "SNOWMOON_ASR_BEAM_SIZE must be a positive integer")
    end
    return { decoder = decoder, beam_size = beam_size }
end
local decoder_options = metric_options()

io.stdout:setvbuf("line")
local function update(optimizer, features, targets, lengths, learning_rate, clip, step, augment)
    if augment ~= nil then features = spec_augment.apply(features, lengths, step, augment) end
    optimizer:zero_grad()
    local logits, output_lengths = model(features, lengths)
    local loss = sm.nn.ctc_loss(logits, targets, output_lengths, speech.blank)
    local value = loss:get()
    assert(value >= 0 and value < math.huge, "speech training loss became non-finite")
    loss:backward()
    if clip and clip > 0 then sm.optim.clip_grad_norm_(parameters, clip) end
    if learning_rate ~= nil then optimizer:step(learning_rate) else optimizer:step() end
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
    local total, loss = metrics.new(decoder_options), 0
    sm.no_grad(function()
        for features, targets, lengths, records in dataset.batches(batch_size) do
            local logits, output_lengths = model(features, lengths)
            metrics.add(total, logits, output_lengths, targets, records, preview)
            if include_loss then
                local value = sm.nn.ctc_loss(logits, targets, output_lengths, speech.blank):get()
                assert(value >= 0 and value < math.huge, "speech validation loss became non-finite")
                loss = loss + #records * value
            end
        end
    end)
    assert(total.utterances == dataset.count and total.words > 0, "invalid LibriSpeech evaluation counts")
    return total, loss / total.utterances
end

local function environment_number(name, default, label, options)
    local raw = os.getenv(name)
    if raw == nil or raw == "" then return default end
    local value = tonumber(raw)
    local minimum = options.minimum == nil and 0 or options.minimum
    assert(value and value == value and value < math.huge and value >= minimum
        and (not options.positive or value > 0)
        and (not options.integer or (value < 2^53 and value % 1 == 0)),
        label .. " must be " .. options.message)
    return value
end

local function train(steps)
    assert(steps and steps >= 1 and steps % 1 == 0, "steps must be a positive integer")
    local lr = environment_number("SNOWMOON_ASR_LR", 0.001, "SNOWMOON_ASR_LR",
        { positive = true, message = "positive and finite" })
    local clip = environment_number("SNOWMOON_ASR_CLIP", 0, "SNOWMOON_ASR_CLIP",
        { message = "finite and non-negative" })
    local schedule_name = os.getenv("SNOWMOON_ASR_SCHEDULE") or "constant"
    assert(schedule_name == "constant" or schedule_name == "warmup_cosine",
        "SNOWMOON_ASR_SCHEDULE must be constant or warmup_cosine")
    local warmup, decay_steps, min_lr = 0, 0, lr
    local schedule
    if schedule_name == "warmup_cosine" then
        warmup = environment_number("SNOWMOON_ASR_WARMUP", 0, "SNOWMOON_ASR_WARMUP",
            { integer = true, message = "a non-negative exact integer" })
        decay_steps = environment_number("SNOWMOON_ASR_DECAY_STEPS", 1000, "SNOWMOON_ASR_DECAY_STEPS",
            { positive = true, integer = true, message = "a positive exact integer" })
        min_lr = environment_number("SNOWMOON_ASR_MIN_LR", 0, "SNOWMOON_ASR_MIN_LR",
            { message = "finite and non-negative" })
        assert(min_lr <= lr, "SNOWMOON_ASR_MIN_LR must not exceed SNOWMOON_ASR_LR")
        assert(decay_steps > warmup, "SNOWMOON_ASR_DECAY_STEPS must exceed SNOWMOON_ASR_WARMUP")
        schedule = sm.optim.schedules.warmup_cosine({ peak_lr = lr, min_lr = min_lr,
            warmup_steps = warmup, total_steps = decay_steps })
    else
        schedule = sm.optim.schedules.constant({ initial_lr = lr })
    end
    local time_masks = environment_number("SNOWMOON_ASR_TIME_MASKS", 0, "SNOWMOON_ASR_TIME_MASKS",
        { integer = true, message = "a non-negative exact integer" })
    local freq_masks = environment_number("SNOWMOON_ASR_FREQ_MASKS", 0, "SNOWMOON_ASR_FREQ_MASKS",
        { integer = true, message = "a non-negative exact integer" })
    local time_width = environment_number("SNOWMOON_ASR_TIME_WIDTH", 8, "SNOWMOON_ASR_TIME_WIDTH",
        { positive = true, integer = true, message = "a positive exact integer" })
    local freq_width = environment_number("SNOWMOON_ASR_FREQ_WIDTH", 4, "SNOWMOON_ASR_FREQ_WIDTH",
        { positive = true, integer = true, message = "a positive exact integer" })
    local augment_seed = environment_number("SNOWMOON_ASR_AUGMENT_SEED", 10213, "SNOWMOON_ASR_AUGMENT_SEED",
        { integer = true, message = "a non-negative exact integer" })
    local seed = environment_number("SNOWMOON_ASR_SEED", 10213, "SNOWMOON_ASR_SEED",
        { integer = true, message = "a non-negative exact integer" })
    local accum = environment_number("SNOWMOON_ASR_ACCUM", 1, "SNOWMOON_ASR_ACCUM",
        { positive = true, integer = true, message = "a positive exact integer" })
    local validate_every = environment_number("SNOWMOON_ASR_VALIDATE_EVERY", 128,
        "SNOWMOON_ASR_VALIDATE_EVERY", { positive = true, integer = true, message = "a positive exact integer" })
    local log_every = environment_number("SNOWMOON_ASR_LOG_EVERY", 50, "SNOWMOON_ASR_LOG_EVERY",
        { positive = true, integer = true, message = "a positive exact integer" })
    local augment = { time_masks = time_masks, freq_masks = freq_masks, time_width = time_width,
        freq_width = freq_width, seed = augment_seed }
    local best_path = os.getenv("SNOWMOON_ASR_BEST")
    if best_path == "" then best_path = nil end
    local validation_path = arg[7] ~= "" and arg[7] or nil
    local function output_path(path)
        local staged = files.destination(path)
        return files.exists(staged) and files.absolute(staged) or staged
    end
    local latest = output_path(destination)
    local train_input = files.absolute(training_path)
    local validation_input = validation_path and files.absolute(validation_path)
    assert(latest ~= train_input and latest ~= validation_input, "ASR checkpoint output would replace a feature cache")
    if best_path ~= nil then
        assert(validation_input, "SNOWMOON_ASR_BEST requires a validation cache")
        local target = output_path(best_path)
        assert(target ~= latest, "SNOWMOON_ASR_BEST must differ from the checkpoint destination")
        assert(target ~= train_input and target ~= validation_input, "ASR best checkpoint output would replace a feature cache")
    end
    local best_metric = os.getenv("SNOWMOON_ASR_BEST_METRIC")
    if best_metric == nil or best_metric == "" then best_metric = "wer" end
    assert(best_metric == "wer" or best_metric == "cer" or best_metric == "loss",
        "SNOWMOON_ASR_BEST_METRIC must be wer, cer, or loss")
    local best_min_delta = environment_number("SNOWMOON_ASR_BEST_MIN_DELTA", 0, "SNOWMOON_ASR_BEST_MIN_DELTA",
        { message = "finite and non-negative" })
    local optimizer = sm.optim.AdamW(parameters, { lr = lr })
    local identity = {
        model = "asr-conv-ctc-v1", cache = training.fingerprint(), batch_size = batch_size,
        seed = seed, lr = lr, optimizer = "AdamW", schedule = schedule_name, clip = clip,
        warmup_steps = warmup, decay_steps = decay_steps, min_lr = min_lr,
        time_masks = time_masks, freq_masks = freq_masks, time_width = time_width,
        freq_width = freq_width, augment_seed = augment_seed, accum = accum,
        validate_every = validate_every, log_every = log_every, accumulation = accum > 1 and "utterance-v1" or nil,
    }
    local function check_identity(saved)
        assert(saved.model == identity.model, "ASR training model identity mismatch")
        assert(saved.cache == identity.cache, "ASR training cache identity mismatch")
        assert(saved.batch_size == identity.batch_size and saved.seed == identity.seed
            and saved.lr == identity.lr and saved.optimizer == identity.optimizer
            and (saved.schedule or "constant") == identity.schedule
            and (saved.clip or 0) == identity.clip
            and (saved.warmup_steps or 0) == identity.warmup_steps
            and (saved.decay_steps or 0) == identity.decay_steps
            and (saved.min_lr or saved.lr) == identity.min_lr
            and (saved.time_masks or 0) == identity.time_masks
            and (saved.freq_masks or 0) == identity.freq_masks
            and (saved.time_width or 8) == identity.time_width
            and (saved.freq_width or 4) == identity.freq_width
            and (saved.augment_seed or 10213) == identity.augment_seed
            and (saved.accum or 1) == identity.accum
            and (saved.validate_every or 128) == identity.validate_every,
            "ASR training settings mismatch")
    end
    local start_step = 0
    if arg[6] and arg[6] ~= "" then
        start_step = checkpoint.load_identity(arg[6], parameters, optimizer, function(saved)
            check_identity(saved)
            assert(saved.accumulation == nil or saved.accumulation == identity.accumulation,
                "unsupported ASR gradient accumulation policy")
            identity.accumulation = saved.accumulation
        end)
    end
    assert(start_step < steps, "checkpoint is already at or beyond the requested step count")
    assert(steps * accum * batch_size < 2^53, "ASR training budget exceeds exact integer range")
    local per_epoch = math.ceil(training.count / batch_size)
    local micro_start = start_step * accum
    local first_epoch, first_offset = math.floor(micro_start / per_epoch), micro_start % per_epoch
    local epoch_plans = {}
    local shuffle_period = 2147483646
    local function plan_epoch(epoch)
        if not epoch_plans[epoch] then
            local skip = epoch == first_epoch and first_offset or 0
            local shuffle_seed = (seed % shuffle_period + epoch % shuffle_period) % shuffle_period + 1
            local batches, counts = training.batches(batch_size, shuffle_seed, skip)
            epoch_plans[epoch] = { batches = batches, counts = counts }
        end
        return epoch_plans[epoch]
    end
    local function consumed(microbatches)
        local epoch, offset = math.floor(microbatches / per_epoch), microbatches % per_epoch
        return epoch * training.count + (offset == 0 and 0 or plan_epoch(epoch).counts[offset])
    end
    local step, recent, count = start_step, 0, 0
    local function next_batch(index)
        local epoch = math.floor(index / per_epoch)
        local features, targets, lengths = plan_epoch(epoch).batches()
        if (index + 1) % per_epoch == 0 then epoch_plans[epoch] = nil end
        return features, targets, lengths
    end
    local start = os.time()
    local validation = validation_path and held_out(validation_path) or nil
    local selection, best_error, best_step
    if best_path then
        selection = { cache = validation.fingerprint(), metric = best_metric,
            min_delta = best_min_delta,
            decoder = decoder_options.decoder, beam_size = decoder_options.decoder == "beam" and decoder_options.beam_size or 1 }
        if files.exists(best_path) then
            assert(start_step > 0, "ASR best checkpoint exists; use a fresh path for a new run")
            local previous = checkpoint.read_training(best_path)
            check_identity(previous.identity)
            assert(previous.identity.accumulation == identity.accumulation and previous.step > 0 and previous.step <= start_step,
                "ASR best checkpoint is outside the resumed training history")
            local saved = previous.selection
            assert(saved and saved.cache == selection.cache and saved.metric == selection.metric
                and (saved.min_delta or 0) == selection.min_delta
                and saved.decoder == selection.decoder and saved.beam_size == selection.beam_size,
                "ASR best checkpoint validation setup mismatch; use a new best checkpoint path")
            best_error, best_step = saved.score, previous.step
        end
    end
    local function report_validation(save_best)
        local total, loss = measure(validation, nil, true)
        local summary = metrics.summary(total)
        print(("Validation %d/%d | CTC %.4f | %s"):format(step, steps, loss, summary))
        if save_best and best_path ~= nil then
            local objective
            if best_metric == "wer" then
                objective = total.words > 0 and total.word_errors / total.words
                    or (total.characters > 0 and total.char_errors / total.characters or loss)
            elseif best_metric == "cer" then
                objective = total.characters > 0 and total.char_errors / total.characters or loss
            else
                objective = loss
            end
            local improved = best_error == nil
                or (best_min_delta == 0 and objective < best_error)
                or (best_min_delta > 0 and objective <= best_error - best_min_delta)
            if improved then
                best_error, best_step = objective, step
                selection.score = objective
                checkpoint.save_identity(best_path, parameters, optimizer, step, identity, selection)
                print(("Saved best validation checkpoint at step %d metric %s | %s")
                    :format(step, best_metric, summary))
            end
        end
    end
    print(("LibriSpeech CTC | %s | %d training utterances | %d steps | schedule %s lr %g clip %g augment %d/%d accum %d seed %d")
        :format(device, training.count, steps, schedule_name, lr, clip, time_masks, freq_masks, accum, seed))
    if validation then report_validation(false) end
    while step < steps do
        optimizer:zero_grad()
        local update_loss = 0
        local first = step * accum
        local budget = consumed(first + accum) - consumed(first)
        local seen = 0
        for offset = 1, accum do
            local features, targets, lengths = next_batch(first + offset - 1)
            local utterances = #targets
            seen = seen + utterances
            local augment_step = identity.accumulation and first + offset - 1 or step
            features = spec_augment.apply(features, lengths, augment_step, augment)
            local logits, output_lengths = model(features, lengths)
            local loss = sm.nn.ctc_loss(logits, targets, output_lengths, speech.blank)
            local value = loss:get()
            assert(value >= 0 and value < math.huge, "speech training loss became non-finite")
            local weight = identity.accumulation and utterances / budget or 1 / accum
            if weight ~= 1 then
                if identity.accumulation then loss = loss * weight else loss = loss / accum end
            end
            loss:backward()
            update_loss = update_loss + (identity.accumulation and value * weight or value)
        end
        assert(seen == budget, "ASR iterator did not match the update utterance budget")
        if clip and clip > 0 then sm.optim.clip_grad_norm_(parameters, clip) end
        optimizer:step(schedule(step))
        if not identity.accumulation then update_loss = update_loss / accum end
        step, recent, count = step + 1, recent + update_loss, count + 1
        if step % log_every == 0 or step == steps then
            print(("Step %d/%d | mean CTC loss %.4f | %ds elapsed")
                :format(step, steps, recent / count, os.difftime(os.time(), start)))
            recent, count = 0, 0
        end
        if step % validate_every == 0 or step == steps then
            checkpoint.save_identity(destination, parameters, optimizer, step, identity)
            if validation then report_validation(true) end
        end
    end
    if validation then
        if best_step then
            print(("Best validation | step %d | %s %.9g"):format(best_step, best_metric, best_error))
        end
        validation.close()
    end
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
                metrics.add(metrics.new(decoder_options), logits, output_lengths, targets, records, examples)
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
