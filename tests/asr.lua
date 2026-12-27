-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local speech = require("examples.asr.librispeech_data")
local metrics = require("examples.asr.metrics")
local acoustic_model = require("examples.asr.asr_model")

return function(device)
    local function tensor(values, shape)
        return sm.tensor(values, shape, { device = device })
    end
    local logits = tensor({ 0, 0, 0, 0, 0, 0 }, { 1, 2, 3 }):requires_grad_()
    local loss = sm.nn.ctc_loss(logits, { { 2 } })
    assert(loss:device() == device and math.abs(loss:get() - math.log(3)) < 1e-6)
    loss:backward()
    check.tensor(logits.grad, { 1, 2, 3 }, { 0, -1 / 3, 1 / 3, 0, -1 / 3, 1 / 3 }, 1e-6)

    local padded = tensor({ 0, 0, 0, 0, 0, 0, 0, 0, 0 }, { 1, 3, 3 }):requires_grad_()
    local repeats = sm.nn.ctc_loss(padded, { { 2, 2 } })
    assert(math.abs(repeats:get() - 1.5 * math.log(3)) < 1e-6)
    check.fails("too short", function() sm.nn.ctc_loss(padded, { { 2, 2 } }, { 2 }) end)
    sm.nn.ctc_loss(padded, { { 2 } }, { 2 }):backward()
    check.tensor(padded.grad, { 1, 3, 3 }, { 0, -1 / 3, 1 / 3, 0, -1 / 3, 1 / 3, 0, 0, 0 }, 1e-6)
    check.fails("cannot contain blanks", function() sm.nn.ctc_loss(padded, { { 1 } }) end)

    local exact = tensor({ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, { 1, 5, 3 }):requires_grad_()
    local unique = sm.nn.ctc_loss(exact, { { 2, 2, 3 } }, { 4 })
    assert(math.abs(unique:get() - 4 * math.log(3) / 3) < 1e-6)
    unique:backward(nil, { retain_graph = true })
    check.tensor(exact.grad, { 1, 5, 3 }, {
        1 / 9, -2 / 9, 1 / 9, -2 / 9, 1 / 9, 1 / 9,
        1 / 9, -2 / 9, 1 / 9, 1 / 9, 1 / 9, -2 / 9, 0, 0, 0,
    }, 1e-6)
    local first_gradient = exact.grad
    exact:zero_grad()
    local seeded = unique * -2.5
    seeded:backward(nil, { retain_graph = device == "cpu" })
    assert((exact.grad - first_gradient * -2.5):abs():max():get() < 1e-6)
    local evaluated = sm.no_grad(sm.nn.ctc_loss, exact, { { 2, 2, 3 } }, { 4 })
    assert(not evaluated:requires_grad() and evaluated:get() == unique:get())
    if device == "cpu" then
        sm.no_grad(exact.set_, exact, 1, 1, 1, 1)
        check.fails("modified in place", function() unique:backward() end)
    end
    local empty = tensor({}, { 1, 0, 3 })
    assert(sm.nn.ctc_loss(empty, { {} }):get() == 0)

    local forced = tensor({ -math.huge, 0, -math.huge, 0, -math.huge, 0 }, { 1, 3, 2 }):requires_grad_()
    check.fails("no finite alignment", function() sm.nn.ctc_loss(forced, { { 2, 2 } }) end)
    check.fails("no finite alignment", function() sm.no_grad(sm.nn.ctc_loss, forced, { { 2, 2 } }) end)
    local sole = sm.nn.ctc_loss(forced, { { 2 } })
    assert(sole:get() == 0)
    sole:backward()
    check.tensor(forced.grad, { 1, 3, 2 }, { 0, 0, 0, 0, 0, 0 })

    local samples, labels, lengths, expected = {}, {}, {}, {}
    local frame_gradient = { 0, -1 / 27, 1 / 27 }
    for i = 1, 9 do
        labels[i], lengths[i] = i == 5 and {} or { 2 }, i == 5 and 0 or 2
        for j = 1, 6 do
            samples[#samples + 1] = 0
            expected[#expected + 1] = i == 5 and 0 or frame_gradient[(j - 1) % 3 + 1]
        end
    end
    local mixed = tensor(samples, { 9, 2, 3 }):requires_grad_()
    local mixed_loss = sm.nn.ctc_loss(mixed, labels, lengths)
    assert(math.abs(mixed_loss:get() - 8 * math.log(3) / 9) < 1e-6)
    mixed_loss:backward()
    check.tensor(mixed.grad, { 9, 2, 3 }, expected, 1e-6)

    local function padded_batch(time, padding)
        local active, data = { 4, 2, 0 }, {}
        for row, length in ipairs(active) do
            for frame = 1, time do
                for class = 1, 3 do
                    data[#data + 1] = frame <= length and math.sin(row + frame * class) or padding
                end
            end
        end
        local input = tensor(data, { 3, time, 3 }):requires_grad_()
        local score = sm.nn.ctc_loss(input, { { 2, 2, 3 }, { 3 }, {} }, active)
        score:backward()
        return score:get(), input.grad:to("cpu"), active
    end

    local original, original_gradient = padded_batch(4, 0)
    local extended, extended_gradient, active = padded_batch(7, 0 / 0)
    assert(original == extended, "extra padded logits changed the mixed CTC loss")
    for row, length in ipairs(active) do
        for frame = 1, 7 do
            for class = 1, 3 do
                local expected_value = frame <= length and original_gradient:get(row, frame, class) or 0
                assert(extended_gradient:get(row, frame, class) == expected_value,
                    "extra padded logits changed a CTC gradient")
            end
        end
    end

    local values = {}
    for i = 1, 24 do values[i] = math.sin(i) end
    local input = tensor(values, { 2, 3, 4 }):transpose(2, 3)
    check.gradient(function(value)
        return sm.nn.ctc_loss(value, { { 1, 1 }, {} }, { 4, 2 }, 3)
    end, { input })

    local targets = { { 2 } }
    local snapshot = sm.grad(function(value)
        local score = sm.nn.ctc_loss(value, targets)
        targets[1][1] = 3
        return score
    end)(logits)
    check.tensor(snapshot, { 1, 2, 3 }, { 0, -1 / 3, 1 / 3, 0, -1 / 3, 1 / 3 }, 1e-6)

    -- Forward-mode derivative of the scalar CTC objective and finite-difference parity.
    local jvp_values, jvp_direction = {}, {}
    for i = 1, 18 do
        jvp_values[i] = math.sin(i * 0.37)
        jvp_direction[i] = math.cos(i * 0.21)
    end
    local jvp_input = tensor(jvp_values, { 1, 3, 6 })
    local jvp_tangent = tensor(jvp_direction, { 1, 3, 6 })
    local jvp_targets = { { 2, 4 } }
    local value, directional = sm.jvp(function(value)
        return sm.nn.ctc_loss(value, jvp_targets)
    end, { jvp_input }, { jvp_tangent })
    local reference_grad = sm.grad(function(value)
        return sm.nn.ctc_loss(value, jvp_targets)
    end)(jvp_input)
    assert((directional - (reference_grad * jvp_tangent):sum()):abs():max():get() <= 2e-6,
        "CTC forward-mode derivative disagrees with reverse gradient")
    local step = 1e-3
    local high = sm.nn.ctc_loss(jvp_input + step * jvp_tangent, jvp_targets)
    local low = sm.nn.ctc_loss(jvp_input - step * jvp_tangent, jvp_targets)
    assert(math.abs(directional:get() - (high:get() - low:get()) / (2 * step)) <= 2e-4,
        "CTC forward-mode derivative disagrees with finite difference")
    assert(math.abs(value:get() - sm.nn.ctc_loss(jvp_input, jvp_targets):get()) <= 1e-5,
        "CTC forward-mode primal value differs from eager loss")
    local hessian_tangent = sm.grad(function(input_value)
        local _, derivative = sm.jvp(function(inner)
            return sm.nn.ctc_loss(inner, jvp_targets)
        end, { input_value }, { jvp_tangent })
        return derivative
    end)(jvp_input)
    assert(hessian_tangent:isfinite():all():get())
    local eps_h = 1e-4
    local upper_grad = sm.grad(function(inner)
        return sm.nn.ctc_loss(inner, jvp_targets)
    end)((jvp_input + eps_h * jvp_tangent):detach())
    local lower_grad = sm.grad(function(inner)
        return sm.nn.ctc_loss(inner, jvp_targets)
    end)((jvp_input - eps_h * jvp_tangent):detach())
    local hessian_numeric = (upper_grad - lower_grad) / (2 * eps_h)
    assert((hessian_tangent - hessian_numeric):abs():max():get() <= 3e-4,
        "CTC Hessian-vector product disagrees with finite differences")
    local tracked_input = sm.tensor(jvp_values, { 1, 3, 6 }, { device = device, requires_grad = true })
    local tracked_value, tracked_direction = sm.jvp(function(inner)
        return sm.nn.ctc_loss(inner, jvp_targets)
    end, { tracked_input }, { jvp_tangent })
    assert(tracked_value:get() == value:get())
    tracked_direction:backward()
    assert(tracked_input.grad ~= nil)
    assert((tracked_input.grad:to("cpu") - hessian_tangent:to("cpu")):abs():max():get() <= 2e-5)

    local decoded = tensor({ 0, 3, 0, 0, 2, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3, 0, 3, 0 }, { 1, 6, 3 })
    assert(table.concat(sm.nn.ctc_decode(decoded, { 5 })[1], ",") == "2,2,3")
    local tokens, blanks = sm.nn.ctc_decode(decoded, { 5 }, 2, true)
    assert(table.concat(tokens[1], ",") == "1,3" and blanks[1] == 3)
    local _, empty_blanks = sm.nn.ctc_decode(empty, nil, nil, true)
    assert(empty_blanks[1] == 0)
    assert(#sm.nn.ctc_decode(empty)[1] == 0)
    local edits, words = sm.data.word_errors("THE RED FROG", "THE BLUE SMALL FROG")
    assert(edits == 2 and words == 3)
    assert(sm.data.word_errors("A B", "") == 2 and sm.data.word_errors("", "A B") == 2)
    local frames = { 2, 1, 2, 3, 1, 2, 1, 1, 1, 2, 2, 2 }
    local scores = {}
    for _, label in ipairs(frames) do
        for class = 1, speech.classes do scores[#scores + 1] = class == label and 1 or 0 end
    end
    local total = metrics.new()
    metrics.add(total, tensor(scores, { 2, 6, speech.classes }), { 5, 3 },
        { { 2, speech.classes, 3 }, { 2 } }, { { text = "A B", id = "first" }, { text = "A", id = "second" } })
    assert(total.frames == 8 and total.blanks == 5 and total.empty == 1)
    assert(total.char_errors == 2 and total.characters == 4 and total.decoded_characters == 3)
    assert(total.word_errors == 3 and total.words == 3 and total.utterances == 2)
    local beam_total = metrics.new({ decoder = "beam", beam_size = 2 })
    metrics.add(beam_total, tensor(scores, { 2, 6, speech.classes }), { 5, 3 },
        { { 2, speech.classes, 3 }, { 2 } }, { { text = "A B", id = "first" }, { text = "A", id = "second" } })
    assert(beam_total.frames == 8 and beam_total.blanks == 5 and beam_total.utterances == 2)
    check.fails("decoder must be greedy or beam", function() metrics.new({ decoder = "greedy_beam" }) end)
    check.fails("beam_size must be a positive integer", function() metrics.new({ beam_size = 0 }) end)
    check.fails("unknown ASR metrics option", function() metrics.new({ beam = 2 }) end)

    local model = acoustic_model(1, 3, device)
    local clean = tensor({ 1, 2, 0, 0, 5, 4, 3, 2 }, { 2, 4, 1 })
    local noisy = tensor({ 1, 2, 20, -20, 5, 4, 3, 2 }, { 2, 4, 1 }):requires_grad_()
    local valid = { 2, 4 }
    local expected = sm.no_grad(model.forward, model, clean, valid)
    local prediction, encoded = model(noisy, valid)
    assert((prediction - expected):abs():max():get() == 0, "padded features changed the encoder output")
    sm.nn.ctc_loss(prediction, { { 2 }, { 3 } }, encoded):backward()
    assert(noisy.grad:get(1, 3, 1) == 0 and noisy.grad:get(1, 4, 1) == 0, "padded features received a gradient")
    if device == "cpu" then
        local ffi = require("ffi")
        local base = os.tmpname()
        os.remove(base)
        local train_cache = base .. ".train.cache"
        local train_cache_alt = base .. ".alt.cache"
        local saved_cache = base .. ".saved.cache"
        local validation_cache = base .. ".validation.cache"
        local fresh_checkpoint = base .. ".fresh.weights"
        local first_checkpoint = base .. ".first.weights"
        local resumed_checkpoint = base .. ".resumed.weights"
        local mismatch_checkpoint = base .. ".mismatch.weights"
        local scheduled_checkpoint = base .. ".scheduled.weights"
        local best_checkpoint = base .. ".best.weights"
        local weighted_cache = base .. ".weighted.cache"
        local other_validation = base .. ".other-validation.cache"
        local paths = { train_cache, train_cache_alt, saved_cache, validation_cache, fresh_checkpoint,
            first_checkpoint, resumed_checkpoint, mismatch_checkpoint, scheduled_checkpoint, best_checkpoint,
            weighted_cache, other_validation }
        local function bytes(path)
            local file = assert(io.open(path, "rb"))
            local content = file:read("*a")
            file:close()
            return content
        end
        local function write_cache(path, entries, scale)
            local file = assert(io.open(path, "wb"))
            assert(file:write("SNOWMOON ASR LOGMEL F32LE V1\n"))
            local samples = ffi.new("float[1]", scale or 0)
            local raw = ffi.string(samples, 4)
            for _, entry in ipairs(entries) do
                assert(file:write(("%s\t%d\t%s\n"):format(entry.id, entry.frames, entry.text)))
                for _ = 1, entry.frames * speech.bands do assert(file:write(raw)) end
            end
            file:close()
        end
        local runner = arg[-2] == "-e" and (arg[-3] or "luajit") or (arg[-1] or "luajit")
        local function run_cli(args, environment)
            local command = (environment and (environment .. " ") or "")
                .. runner .. " examples/asr/asr.lua " .. args .. " 2>&1"
            local handle = assert(io.popen(command, "r"))
            local output = handle:read("*a")
            handle:close()
            return output
        end
        local ok, failure = pcall(function()
            write_cache(train_cache, {
                { id = "1-1-1", frames = 24, text = "AB" },
                { id = "1-2-1", frames = 28, text = "C" },
            }, 0)
            write_cache(train_cache_alt, {
                { id = "1-1-1", frames = 24, text = "AB" },
                { id = "1-2-1", frames = 28, text = "C" },
            }, 0.5)
            write_cache(validation_cache, {
                { id = "2-1-1", frames = 24, text = "D" },
            }, 0)
            local opened = speech.open(train_cache, device)
            local original = opened.fingerprint()
            assert(os.rename(train_cache, saved_cache))
            assert(os.rename(train_cache_alt, train_cache))
            local replacement = speech.open(train_cache, device)
            assert(replacement.fingerprint() ~= original and opened.fingerprint() == original,
                "an open ASR cache must retain the identity of the file used for batching")
            replacement.close()
            opened.close()
            assert(os.rename(train_cache, train_cache_alt))
            assert(os.rename(saved_cache, train_cache))
            local function train(cache, checkpoint, steps, resume, validation, environment)
                local output = run_cli(("train '%s' '%s' %d cpu '%s' '%s'"):format(
                    cache, checkpoint, steps, resume or "", validation or ""), environment)
                assert(not output:find("traceback", 1, true), output)
                assert(output:find("Saved speech checkpoint", 1, true), output)
                return output
            end
            local fresh_log = train(train_cache, fresh_checkpoint, 2)
            local first_log = train(train_cache, first_checkpoint, 1)
            assert(first_log:find("Step 1/1", 1, true), first_log)
            local resumed_log = train(train_cache, resumed_checkpoint, 2, first_checkpoint)
            assert(resumed_log:find("2 steps", 1, true) and resumed_log:find("Step 2/2", 1, true), resumed_log)
            assert(bytes(resumed_checkpoint) == bytes(fresh_checkpoint),
                "ASR resumed checkpoint bytes diverged from uninterrupted training")
            assert(fresh_log:find("Step 2/2", 1, true), fresh_log)

            local before_mismatch = bytes(resumed_checkpoint)
            local mismatch_output = run_cli(("train '%s' '%s' 3 cpu '%s' ''"):format(
                train_cache_alt, mismatch_checkpoint, resumed_checkpoint))
            assert(not mismatch_output:find("Saved speech checkpoint", 1, true),
                "ASR resume unexpectedly accepted a changed cache")
            assert(mismatch_output:find("ASR training cache identity mismatch", 1, true), mismatch_output)
            assert(bytes(resumed_checkpoint) == before_mismatch,
                "failed ASR identity load modified the checkpoint")

            local diagnose_output = run_cli(("diagnose '%s' '%s' '%s' cpu"):format(
                train_cache, resumed_checkpoint, validation_cache))
            assert(not diagnose_output:find("traceback", 1, true), diagnose_output)
            assert(diagnose_output:find("Checkpoint step 2 development", 1, true), diagnose_output)
            assert(diagnose_output:find("Untrained development", 1, true), diagnose_output)

            local beyond_output = run_cli(("train '%s' '%s' 2 cpu '%s' ''"):format(
                train_cache, mismatch_checkpoint, resumed_checkpoint))
            assert(not beyond_output:find("Saved speech checkpoint", 1, true)
                and beyond_output:find("already at or beyond", 1, true), beyond_output)

            local scheduled_environment = string.format(
                "SNOWMOON_ASR_LR=0.002 SNOWMOON_ASR_CLIP=1 SNOWMOON_ASR_SCHEDULE=warmup_cosine "
                .. "SNOWMOON_ASR_WARMUP=1 SNOWMOON_ASR_DECAY_STEPS=4 SNOWMOON_ASR_MIN_LR=0.0002 "
                .. "SNOWMOON_ASR_TIME_MASKS=1 SNOWMOON_ASR_FREQ_MASKS=1 "
                .. "SNOWMOON_ASR_ACCUM=2 SNOWMOON_ASR_VALIDATE_EVERY=1 SNOWMOON_ASR_LOG_EVERY=1 SNOWMOON_ASR_SEED=42 "
                .. "SNOWMOON_ASR_BEST='%s' SNOWMOON_ASR_BEST_METRIC=loss", best_checkpoint)
            local scheduled_output = train(train_cache, scheduled_checkpoint, 2, "", validation_cache,
                scheduled_environment)
            assert(scheduled_output:find("schedule warmup_cosine lr 0.002 clip 1 augment 1/1 accum 2 seed 42", 1, true),
                scheduled_output)
            assert(scheduled_output:find("Saved best validation checkpoint", 1, true)
                and scheduled_output:find("metric loss", 1, true)
                and scheduled_output:find("Validation 1/2", 1, true), scheduled_output)
            assert(bytes(scheduled_checkpoint) ~= bytes(fresh_checkpoint),
                "ASR schedule options did not affect training")
            assert(bytes(best_checkpoint) ~= "", "ASR best validation checkpoint was not written")
            local asr_checkpoint = require("examples.asr.asr_checkpoint")
            local codec = require("snowmoon.checkpoint.codec")
            local files = require("snowmoon.core.checkpoint_file")
            local state = files.with_file(best_checkpoint, "rb", codec.read)
            assert(state.training.selection.metric == "loss" and state.training.selection.decoder == "greedy")
            assert(state.training.selection.min_delta == 0)
            state.training.selection.min_delta = -1
            files.with_file(best_checkpoint, "wb", function(file) codec.write(file, state) end)
            check.fails("invalid ASR validation selection", function() asr_checkpoint.read_training(best_checkpoint) end)
            state.training.selection.min_delta = nil
            state.training.selection.score = 0
            files.with_file(best_checkpoint, "wb", function(file) codec.write(file, state) end)
            local previous_best = bytes(best_checkpoint)
            write_cache(other_validation, { { id = "2-1-1", frames = 24, text = "D" } }, 0.5)
            local changed_validation = run_cli(("train '%s' '%s' 3 cpu '%s' '%s'"):format(
                train_cache, mismatch_checkpoint, scheduled_checkpoint, other_validation), scheduled_environment)
            assert(changed_validation:find("ASR best checkpoint validation setup mismatch", 1, true), changed_validation)
            assert(not files.exists(mismatch_checkpoint))
            local changed_threshold = run_cli(("train '%s' '%s' 3 cpu '%s' '%s'"):format(
                train_cache, mismatch_checkpoint, scheduled_checkpoint, validation_cache),
                scheduled_environment .. " SNOWMOON_ASR_BEST_MIN_DELTA=0.1")
            assert(changed_threshold:find("ASR best checkpoint validation setup mismatch", 1, true), changed_threshold)
            assert(not files.exists(mismatch_checkpoint))
            local retained = train(train_cache, mismatch_checkpoint, 3, scheduled_checkpoint, validation_cache,
                scheduled_environment)
            assert(retained:find("Best validation | step " .. state.training.step .. " | loss 0", 1, true), retained)
            assert(bytes(best_checkpoint) == previous_best, "a resumed ASR run replaced a better checkpoint")
            local preserved_cache = bytes(train_cache)
            local aliased = run_cli(("train '%s' '%s' 1 cpu '' ''"):format(train_cache, train_cache))
            assert(aliased:find("ASR checkpoint output would replace a feature cache", 1, true), aliased)
            assert(bytes(train_cache) == preserved_cache)

            local entries = {}
            for index = 1, 9 do
                entries[index] = { id = "3-1-" .. index, frames = index == 9 and 64 or 24, text = "A" }
            end
            write_cache(weighted_cache, entries, 0.25)
            local dataset = speech.open(weighted_cache, "cpu")
            local baseline = acoustic_model(speech.bands, speech.classes, "cpu")
            local batches = dataset.batches(8, 10214)
            local reference, legacy_reference = sm.no_grad(function()
                local weighted, unweighted = 0, 0
                for _ = 1, 2 do
                    local features, targets, batch_lengths = batches()
                    local prediction, output_lengths = baseline(features, batch_lengths)
                    local batch_loss = sm.nn.ctc_loss(prediction, targets, output_lengths, speech.blank):get()
                    weighted = weighted + batch_loss * #targets / dataset.count
                    unweighted = unweighted + batch_loss / 2
                end
                return weighted, unweighted
            end)
            dataset.close()
            assert(math.abs(reference - legacy_reference) > 1e-3)
            local function reported_loss(log)
                return assert(tonumber(log:match("mean CTC loss ([%d.]+)")), log)
            end
            local weighted_run = train(weighted_cache, fresh_checkpoint, 1, "", "", "SNOWMOON_ASR_ACCUM=2")
            assert(math.abs(reported_loss(weighted_run) - reference) < 5.1e-5, weighted_run)
            local weighted_identity = asr_checkpoint.read_training(fresh_checkpoint).identity
            assert(weighted_identity.accumulation == "utterance-v1")
            local whole = speech.open(weighted_cache, "cpu")
            local features, targets, whole_lengths = whole.batches(whole.count)()
            whole.close()
            local prediction, output_lengths = baseline(features, whole_lengths)
            local whole_loss = sm.nn.ctc_loss(prediction, targets, output_lengths, speech.blank)
            assert(math.abs(whole_loss:get() - reference) < 1e-5, "individual microbatch scores differ from the full batch")
            local full_parameters = baseline:parameters()
            local whole_optimizer = sm.optim.AdamW(full_parameters, { lr = 0.001 })
            whole_loss:backward()
            whole_optimizer:step()
            local accumulated = acoustic_model(speech.bands, speech.classes, "cpu"):parameters()
            local accumulated_optimizer = sm.optim.AdamW(accumulated, { lr = 0.001 })
            asr_checkpoint.load(fresh_checkpoint, accumulated, accumulated_optimizer)
            local whole_states, accumulated_states = whole_optimizer:state_dict().states, accumulated_optimizer:state_dict().states
            for index, parameter in ipairs(full_parameters) do
                assert((parameter - accumulated[index]):abs():max():get() < 2e-5, "accumulated weights differ from the full batch")
                for _, moment in ipairs({ "first", "second" }) do
                    local difference = (whole_states[index][moment] - accumulated_states[index][moment]):abs():max():get()
                    assert(difference < 1e-6, "accumulated AdamW " .. moment .. " moment differs from the full batch")
                end
            end
            weighted_identity.accumulation = nil
            local fresh_parameters = acoustic_model(speech.bands, speech.classes, "cpu"):parameters()
            asr_checkpoint.save_identity(first_checkpoint, fresh_parameters, sm.optim.AdamW(fresh_parameters, { lr = 0.001 }),
                0, weighted_identity)
            local legacy_run = train(weighted_cache, resumed_checkpoint, 1, first_checkpoint, "", "SNOWMOON_ASR_ACCUM=2")
            assert(math.abs(reported_loss(legacy_run) - legacy_reference) < 5.1e-5, legacy_run)
            assert(asr_checkpoint.read_training(resumed_checkpoint).identity.accumulation == nil)

            local multi = "SNOWMOON_ASR_ACCUM=3 SNOWMOON_ASR_TIME_MASKS=1 SNOWMOON_ASR_FREQ_MASKS=1"
                .. " SNOWMOON_ASR_SEED=9007199254740991"
            train(weighted_cache, fresh_checkpoint, 3, "", "", multi)
            train(weighted_cache, first_checkpoint, 1, "", "", multi)
            train(weighted_cache, resumed_checkpoint, 3, first_checkpoint, "", multi)
            assert(bytes(fresh_checkpoint) == bytes(resumed_checkpoint),
                "utterance-weighted accumulation with augmentation diverged across restart")
            print("PASS ASR unequal microbatch loss and AdamW parity, legacy accumulation, and augmented resume")
            local best_diagnose = run_cli(("diagnose '%s' '%s' '%s' cpu"):format(
                train_cache, best_checkpoint, validation_cache))
            assert(not best_diagnose:find("traceback", 1, true)
                and best_diagnose:find("Checkpoint step", 1, true), best_diagnose)
            local invalid_environment = run_cli(("train '%s' '%s' 1 cpu '' ''"):format(
                train_cache, scheduled_checkpoint), "SNOWMOON_ASR_SCHEDULE=invalid")
            assert(not invalid_environment:find("Saved speech checkpoint", 1, true)
                and invalid_environment:find("SNOWMOON_ASR_SCHEDULE must be constant or warmup_cosine", 1, true),
                invalid_environment)
            local invalid_seed = run_cli(("train '%s' '%s' 1 cpu '' ''"):format(
                train_cache, scheduled_checkpoint), "SNOWMOON_ASR_SEED=-1")
            local invalid_log = run_cli(("train '%s' '%s' 1 cpu '' ''"):format(
                train_cache, scheduled_checkpoint), "SNOWMOON_ASR_LOG_EVERY=0")
            assert(not invalid_log:find("Saved speech checkpoint", 1, true)
                and invalid_log:find("SNOWMOON_ASR_LOG_EVERY must be a positive exact integer", 1, true),
                invalid_log)
            assert(not invalid_seed:find("Saved speech checkpoint", 1, true)
                and invalid_seed:find("SNOWMOON_ASR_SEED must be a non-negative exact integer", 1, true),
                invalid_seed)
            local invalid_accum = run_cli(("train '%s' '%s' 1 cpu '' ''"):format(
                train_cache, scheduled_checkpoint), "SNOWMOON_ASR_ACCUM=0")
            assert(not invalid_accum:find("Saved speech checkpoint", 1, true)
                and invalid_accum:find("SNOWMOON_ASR_ACCUM must be a positive exact integer", 1, true),
                invalid_accum)
            local invalid_cadence = run_cli(("train '%s' '%s' 1 cpu '' ''"):format(
                train_cache, scheduled_checkpoint), "SNOWMOON_ASR_VALIDATE_EVERY=0")
            assert(not invalid_cadence:find("Saved speech checkpoint", 1, true)
                and invalid_cadence:find("SNOWMOON_ASR_VALIDATE_EVERY must be a positive exact integer", 1, true),
                invalid_cadence)
            local invalid_delta = run_cli(("train '%s' '%s' 1 cpu '' ''"):format(
                train_cache, scheduled_checkpoint), "SNOWMOON_ASR_BEST_MIN_DELTA=-1")
            assert(not invalid_delta:find("Saved speech checkpoint", 1, true)
                and invalid_delta:find("SNOWMOON_ASR_BEST_MIN_DELTA must be finite and non-negative", 1, true),
                invalid_delta)
            local invalid_metric = run_cli(("train '%s' '%s' 1 cpu '' ''"):format(
                train_cache, scheduled_checkpoint), "SNOWMOON_ASR_BEST_METRIC=bleu")
            assert(not invalid_metric:find("Saved speech checkpoint", 1, true)
                and invalid_metric:find("SNOWMOON_ASR_BEST_METRIC must be wer, cer, or loss", 1, true),
                invalid_metric)
            local invalid_decoder = run_cli(("diagnose '%s' '%s' '%s' cpu"):format(
                train_cache, fresh_checkpoint, validation_cache), "SNOWMOON_ASR_DECODER=invalid")
            assert(not invalid_decoder:find("Untrained development", 1, true)
                and invalid_decoder:find("SNOWMOON_ASR_DECODER must be greedy or beam", 1, true),
                invalid_decoder)
            local beam_diagnose = run_cli(("diagnose '%s' '%s' '%s' cpu"):format(
                train_cache, best_checkpoint, validation_cache), "SNOWMOON_ASR_DECODER=beam SNOWMOON_ASR_BEAM_SIZE=2")
            assert(not beam_diagnose:find("traceback", 1, true)
                and beam_diagnose:find("Checkpoint step", 1, true), beam_diagnose)
            print("PASS cpu ASR training CLI identity, schedule/clipping/accumulation/validation cadence/seed, best metric/min-delta selection, beam decoding, mismatch, and diagnose")
        end)
        for _, path in ipairs(paths) do os.remove(path) end
        if not ok then error(failure, 0) end
    end
    print("PASS " .. device .. " CTC alignments, numerical gradients, decoding, and word errors")
end
