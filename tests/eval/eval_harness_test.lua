-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.eval_harness")

return function(device)
    local cf_vocab = fixture.cf_vocab
    local char_ids = {}
    for index = 1, #fixture.cf_alphabet do
        char_ids[fixture.cf_alphabet:sub(index, index)] = index
    end
    local function encode_cf(text)
        local ids = {}
        for index = 1, #text do
            local char = text:sub(index, index)
            ids[index] = assert(char_ids[char], "CF fixture alphabet is missing: " .. char)
        end
        return ids
    end
    local function tokenize_choice(prompt, choice)
        return encode_cf(prompt), encode_cf(choice)
    end
    local function sequence_key(ids)
        local parts = {}
        for index = 1, #ids do parts[index] = tostring(ids[index]) end
        return table.concat(parts, ",")
    end
    local cf_lookup = {}
    for _, sequence in ipairs(fixture.sequences) do
        cf_lookup[sequence_key(sequence.ids)] = sequence
    end
    local function cf_forward_lookup(lookup)
        return function(input_ids)
            local row = input_ids:to_table()[1]
            local ids = {}
            for index = 1, #row do ids[index] = tonumber(row[index]) end
            local sequence = assert(lookup[sequence_key(ids)], "missing CF fixture logits")
            return sm.tensor(sequence.logits, sequence.shape, { device = device, dtype = "float32" })
        end
    end
    local cf_forward = cf_forward_lookup(cf_lookup)
    local shifted_lookup = {}
    for key, sequence in pairs(cf_lookup) do
        local logits = {}
        for index = 1, #sequence.logits do
            local token = (index - 1) % cf_vocab + 1
            logits[index] = token == 2 and sequence.logits[index] + 1.0 or sequence.logits[index]
        end
        shifted_lookup[key] = { shape = sequence.shape, logits = logits }
    end
    local shifted_cf_forward = cf_forward_lookup(shifted_lookup)

    local function metrics_map(metrics)
        local map = {}
        for _, entry in ipairs(metrics) do
            local key = entry.metric .. "/" .. entry.mode
            assert(map[key] == nil, "duplicate metric/mode " .. key)
            map[key] = entry
        end
        return map
    end
    local function assert_metrics(actual, expected, tolerance, label)
        local actual_map = metrics_map(actual)
        local expected_map = metrics_map(expected)
        local count = 0
        for key in pairs(expected_map) do count = count + 1 end
        local actual_count = 0
        for _ in pairs(actual_map) do actual_count = actual_count + 1 end
        assert(actual_count == count, label .. " metric/mode count mismatch")
        for key, expected_entry in pairs(expected_map) do
            local actual_entry = assert(actual_map[key], label .. " missing " .. key)
            assert(actual_entry.count == expected_entry.count, label .. " count " .. key)
            assert(math.abs(actual_entry.value - expected_entry.value) <= tolerance,
                ("%s %s: expected %.12g got %.12g"):format(label, key,
                    expected_entry.value, actual_entry.value))
        end
    end
    local function close(actual, expected, tolerance, label)
        assert(math.abs(actual - expected) <= tolerance,
            ("%s: expected %.12g got %.12g"):format(label, expected, actual))
    end

    -- Held-out separation, decontamination, and evaluation metadata validation.
    assert(sm.eval.normalize_text("  Alpha\t BETA  gamma\n") == "alpha beta gamma")
    assert(#sm.eval.word_ngrams("a b c d", 2) == 3)
    local decon = fixture.decontamination
    local clean = sm.eval.decontaminate(decon.evaluation, decon.corpus_clean, { ngram_size = 8 })
    assert(clean.clean == true and clean.contaminated == false and clean.match_count == 0)
    local contaminated = sm.eval.decontaminate(decon.evaluation, decon.corpus_contaminated, { ngram_size = 8 })
    assert(contaminated.contaminated == true and contaminated.clean == false
        and contaminated.match_count == 1)
    assert(contaminated.matches[1].evaluation_index == 1
        and contaminated.matches[1].corpus_index == 1)
    assert(contaminated.matches[1].ngram == decon.expected_ngram)
    local partial = sm.eval.decontaminate(decon.evaluation, decon.corpus_partial, { ngram_size = 8 })
    assert(partial.clean == true, "seven-word overlap must not match an eight-word ngram")
    local seven = sm.eval.decontaminate(decon.evaluation, decon.corpus_partial, { ngram_size = 7 })
    assert(seven.contaminated == true, "seven-word overlap must match a seven-word ngram")
    local multiple = sm.eval.decontaminate({
        "alpha beta gamma delta epsilon zeta eta theta one",
        "preface alpha beta gamma delta epsilon zeta eta theta two",
    }, { "corpus alpha beta gamma delta epsilon zeta eta theta suffix" }, { ngram_size = 8 })
    assert(multiple.match_count == 2 and multiple.matched_evaluation_count == 2
        and multiple.matched_corpus_count == 1)
    assert(#multiple.matched_evaluation_indices == 2 and multiple.matched_evaluation_indices[1] == 1
        and multiple.matched_evaluation_indices[2] == 2)
    assert(multiple.matches[1].evaluation_index == 1 and multiple.matches[2].evaluation_index == 2)
    assert(multiple.scope.evaluation_items == 2 and multiple.scope.corpus_items == 1
        and multiple.scope.ngram_size == 8)
    check.fails("unknown decontamination option", function()
        sm.eval.decontaminate({ "a" }, { "b" }, { field = "prompt" })
    end)

    local base_splits = {
        train = fixture.train_items,
        validation = fixture.validation_items,
        test = fixture.test_items,
    }
    local cf_spec = {
        name = "fixture_cf",
        formulation = "cf",
        model_phase = "base",
        splits = base_splits,
    }
    local cf_task = sm.eval.task(cf_spec)
    assert(#cf_task.contamination_checks == 2)
    assert(cf_task.contamination_checks[1].clean == true
        and cf_task.contamination_checks[2].clean == true)
    check.fails("unknown eval task field", function()
        sm.eval.task({ name = "x", formulation = "fg", model_phase = "base",
            splits = { validation = { { id = "x", prompt = "p", target = "t" } } }, extra = true })
    end)
    check.fails("eval task name must be a nonempty string", function()
        sm.eval.task({ name = "", formulation = "fg", model_phase = "base",
            splits = { validation = { { id = "x", prompt = "p", target = "t" } } } })
    end)
    check.fails("eval task requires a validation or test split", function()
        sm.eval.task({ name = "x", formulation = "fg", model_phase = "base",
            splits = { train = { { id = "x", prompt = "p", target = "t" } } } })
    end)
    check.fails("task item id must be unique across splits", function()
        sm.eval.task({ name = "x", formulation = "fg", model_phase = "base", splits = {
            validation = { { id = "same", prompt = "one prompt", target = "t" } },
            test = { { id = "same", prompt = "different prompt", target = "t" } },
        } })
    end)
    check.fails("held-out split overlap between validation and test", function()
        sm.eval.task({ name = "x", formulation = "fg", model_phase = "base", splits = {
            validation = { { id = "one", prompt = "same prompt", target = "t" } },
            test = { { id = "two", prompt = "  SAME   prompt ", target = "t" } },
        } })
    end)
    check.fails("duplicate task item prompt in split validation", function()
        sm.eval.task({ name = "x", formulation = "fg", model_phase = "base", splits = {
            validation = {
                { id = "one", prompt = "same prompt", target = "t" },
                { id = "two", prompt = "same prompt", target = "u" },
            },
        } })
    end)

    local contaminated_train = {
        { id = "poison", prompt = "preface words " .. fixture.validation_items[1].prompt,
            choices = fixture.validation_items[1].choices, answer = 1, mode = "plain" },
    }
    check.fails("contaminated evaluation prompt", function()
        sm.eval.task({ name = "poison_task", formulation = "cf", model_phase = "base",
            splits = { train = contaminated_train, validation = fixture.validation_items } })
    end)
    local tolerated = sm.eval.task({ name = "poison_task", formulation = "cf", model_phase = "base",
        splits = { train = contaminated_train, validation = fixture.validation_items } },
        { reject_contamination = false })
    assert(tolerated.contamination_checks[1].clean == false
        and tolerated.contamination_checks[1].match_count == 1)
    check.fails("contaminated evaluation prompt", function()
        sm.eval.task({ name = "external_poison", formulation = "cf", model_phase = "base",
            splits = { validation = fixture.validation_items } },
            { decontamination_corpus = { "lead in " .. fixture.validation_items[2].prompt } })
    end)

    check.fails("after_sft long-context evaluation requires model_phase = post_training", function()
        sm.eval.task({ name = "bad", formulation = "fg", model_phase = "base",
            long_context = "after_sft",
            splits = { validation = { { id = "x", prompt = "p", target = "t" } } } })
    end)
    check.fails("ruler_style long-context evaluation requires model_phase = base", function()
        sm.eval.task({ name = "bad", formulation = "fg", model_phase = "post_training",
            long_context = "ruler_style",
            splits = { validation = { { id = "x", prompt = "p", target = "t" } } } })
    end)
    check.fails("eval task long_context must be none, ruler_style, or after_sft", function()
        sm.eval.task({ name = "bad", formulation = "fg", model_phase = "base",
            long_context = "ruler", splits = { validation = { { id = "x", prompt = "p", target = "t" } } } })
    end)
    check.fails("task item choices must contain at least two entries", function()
        sm.eval.task({ name = "bad", formulation = "cf", model_phase = "base",
            splits = { validation = { { id = "x", prompt = "p", choices = { "a" }, answer = 1 } } } })
    end)
    check.fails("task item answer is outside the choice range", function()
        sm.eval.task({ name = "bad", formulation = "cf", model_phase = "base",
            splits = { validation = { { id = "x", prompt = "p", choices = { "a", "b" }, answer = 3 } } } })
    end)
    check.fails("task choices count must be consistent across items", function()
        sm.eval.task({ name = "bad", formulation = "cf", model_phase = "base",
            splits = { validation = {
                { id = "x", prompt = "p", choices = { "a", "b" }, answer = 1 },
                { id = "y", prompt = "q", choices = { "a", "b", "c" }, answer = 1 },
            } } })
    end)
    check.fails("task item mode 'all' is reserved", function()
        sm.eval.task({ name = "bad", formulation = "fg", model_phase = "base",
            splits = { validation = { { id = "x", prompt = "p", target = "t", mode = "all" } } } })
    end)
    check.fails("fg task item target must be a nonempty string", function()
        sm.eval.task({ name = "bad", formulation = "fg", model_phase = "base",
            splits = { validation = { { id = "x", prompt = "p", target = "" } } } })
    end)

    -- Conditional/cloze log-likelihood evaluation against an independent NumPy oracle.
    local provenance = { checkpoint = "ckpt-a", step = 100, decay_stage = "stable", decay_progress = 0 }
    local cf_report = sm.eval.evaluate(cf_task, {
        split = "validation", forward = cf_forward, tokenize_choice = tokenize_choice,
        normalization = "char", device = device, provenance = provenance,
    })
    assert(cf_report.schema == "snowmoon.eval.v1" and cf_report.split == "validation"
        and cf_report.final_test == false)
    assert(cf_report.task.name == "fixture_cf" and cf_report.task.formulation == "cf"
        and cf_report.task.model_phase == "base" and cf_report.task.long_context == "none")
    assert(cf_report.provenance.decay_stage == "stable"
        and cf_report.provenance.decay_progress == 0)
    assert(#cf_report.runs == 1 and cf_report.runs[1].label == "deterministic")
    assert(#cf_report.runs[1].items == #fixture.validation_items)
    for index, expected_item in ipairs(fixture.validation_reference.items) do
        local actual = cf_report.runs[1].items[index]
        assert(actual.id == expected_item.id and actual.mode == fixture.validation_items[index].mode)
        assert(actual.predicted_choice == expected_item.predicted_choice
            and actual.predicted_raw_choice == expected_item.predicted_raw_choice)
        assert(actual.correct == expected_item.correct and actual.raw_correct == expected_item.raw_correct)
        close(actual.gold_logprob, expected_item.gold_logprob, 1e-10, actual.id .. " gold_logprob")
        close(actual.gold_score, expected_item.gold_score, 1e-10, actual.id .. " gold_score")
        close(actual.gold_probability, expected_item.gold_probability, 1e-10, actual.id .. " gold_probability")
        close(actual.gold_log_loss, expected_item.gold_log_loss, 1e-10, actual.id .. " gold_log_loss")
        for choice = 1, #expected_item.choices do
            close(actual.choice_logprobs[choice], expected_item.choice_logprobs[choice], 1e-10,
                actual.id .. " logprob " .. choice)
            close(actual.choice_scores[choice], expected_item.choice_scores[choice], 1e-10,
                actual.id .. " score " .. choice)
            close(actual.choice_probabilities[choice], expected_item.choice_probabilities[choice], 1e-10,
                actual.id .. " probability " .. choice)
            local detail = expected_item.choices[choice]
            assert(actual.choice_token_counts[choice] == detail.token_count)
            assert(actual.choice_character_counts[choice] == detail.char_count)
        end
    end
    assert_metrics(cf_report.metrics, fixture.validation_reference.metrics, 1e-10, "CF validation")
    assert_metrics(cf_report.runs[1].metrics, fixture.validation_reference.metrics, 1e-10, "CF run")
    assert(#cf_report.metrics == 15, "CF report must retain all mode/metric matrix rows")
    assert(#cf_report.seed_summary == 0)

    -- Token normalization and option validation.
    local token_report = sm.eval.evaluate(cf_task, {
        split = "validation", forward = cf_forward, tokenize_choice = tokenize_choice,
        normalization = "token", device = device,
    })
    assert(token_report.settings.normalization == "token")
    for _, item in ipairs(token_report.runs[1].items) do
        for choice = 1, #item.choices do
            close(item.choice_scores[choice], item.choice_logprobs[choice] / item.choice_token_counts[choice],
                1e-12, "token normalization " .. item.id)
        end
    end
    check.fails("unknown eval option", function()
        sm.eval.evaluate(cf_task, { split = "validation", forward = cf_forward,
            tokenize_choice = tokenize_choice, device = device, typo = true })
    end)
    check.fails("CF/MCF eval requires tokenize_choice", function()
        sm.eval.evaluate(cf_task, { split = "validation", forward = cf_forward, device = device })
    end)
    check.fails("eval normalization must be char, byte, token, or none", function()
        sm.eval.evaluate(cf_task, { split = "validation", forward = cf_forward,
            tokenize_choice = tokenize_choice, normalization = "bad", device = device })
    end)
    check.fails("eval split must be validation or test", function()
        sm.eval.evaluate(cf_task, { split = "train", forward = cf_forward,
            tokenize_choice = tokenize_choice, device = device })
    end)
    check.fails("final test split is held out; pass allow_final_test=true explicitly", function()
        sm.eval.evaluate(cf_task, { split = "test", forward = cf_forward,
            tokenize_choice = tokenize_choice, device = device })
    end)
    local test_report = sm.eval.evaluate(cf_task, {
        split = "test", allow_final_test = true, forward = cf_forward,
        tokenize_choice = tokenize_choice, device = device,
        provenance = { checkpoint = "ckpt-test", step = 300, decay_stage = "cooldown", decay_progress = 0.5 },
    })
    assert(test_report.final_test == true and test_report.task.name == "fixture_cf")
    assert_metrics(test_report.metrics, fixture.test_reference.metrics, 1e-10, "CF test")
    assert(#test_report.metrics == 15)
    for _, formulation in ipairs({ "mcf", "probability" }) do
        local alias_task = sm.eval.task({
            name = "fixture_" .. formulation, formulation = formulation, model_phase = "base",
            splits = { validation = fixture.validation_items },
        })
        local alias_report = sm.eval.evaluate(alias_task, {
            split = "validation", forward = cf_forward, tokenize_choice = tokenize_choice,
            normalization = "char", device = device,
        })
        assert(alias_report.task.formulation == formulation)
        assert_metrics(alias_report.metrics, fixture.validation_reference.metrics, 1e-10,
            formulation .. " alias")
    end

    -- Free-form generation against the independent greedy oracle and existing text metrics.
    local fg = fixture.fg
    local function encode_fg(prompt)
        local ids = {}
        for index = 1, #prompt do
            local byte = prompt:byte(index)
            assert(byte >= 97 and byte <= 122, "FG prompt must be lowercase a-z")
            ids[index] = ((byte - 97) % 8) + 1
        end
        return ids
    end
    local function decode_fg(ids)
        local words = {}
        for index = 1, #ids do
            words[index] = assert(fg.tokens[tonumber(ids[index])], "FG token out of range")
        end
        return table.concat(words, " ")
    end
    local function fg_forward(input_ids)
        local raw = input_ids:to_table()[1]
        local time = #raw
        local values = {}
        local prefix = 0
        for t = 1, time do
            prefix = prefix + tonumber(raw[t])
            for token = 1, fg.vocab do
                values[#values + 1] = ((prefix * 5 + t * 7 + token * 11) % 23) / 4 - 2.5
            end
        end
        return sm.tensor(values, { 1, time, fg.vocab }, { device = device, dtype = "float32" })
    end
    local fg_spec = {
        name = "fixture_fg",
        formulation = "fg",
        model_phase = "post_training",
        splits = { validation = fg.validation_items, test = fg.test_items },
    }
    local fg_task = sm.eval.task(fg_spec)
    local fg_report = sm.eval.evaluate(fg_task, {
        split = "validation", forward = fg_forward, encode = encode_fg, decode = decode_fg,
        device = device, generation_options = { max_new_tokens = fg.max_new_tokens, do_sample = false },
        provenance = provenance,
    })
    assert(fg_report.task.formulation == "fg" and fg_report.task.model_phase == "post_training")
    assert(fg_report.settings.seeds ~= nil and #fg_report.settings.seeds == 0)
    assert(#fg_report.runs == 1 and fg_report.runs[1].label == "greedy")
    for index, expected_item in ipairs(fg.validation_reference.items) do
        local actual = fg_report.runs[1].items[index]
        assert(actual.id == expected_item.id)
        assert(actual.prediction == expected_item.prediction)
        assert(actual.target == expected_item.target)
        assert(actual.extracted == expected_item.prediction)
        assert(actual.generated_tokens == expected_item.generated_tokens)
        assert(actual.correct == expected_item.correct)
        assert(actual.normalized_correct == expected_item.normalized_correct)
    end
    assert_metrics(fg_report.metrics, fg.validation_reference.metrics, 1e-12, "FG validation")
    assert(#fg_report.metrics == 9, "FG report must retain all mode/metric matrix rows")
    local fg_lower_task = sm.eval.task({
        name = "fixture_fg_lower", formulation = "fg", model_phase = "post_training",
        exact_match_lowercase = true, splits = { validation = fg.validation_items },
    })
    local fg_lower = sm.eval.evaluate(fg_lower_task, {
        split = "validation", forward = fg_forward, encode = encode_fg, decode = decode_fg,
        device = device, generation_options = { max_new_tokens = fg.max_new_tokens, do_sample = false },
    })
    assert_metrics(fg_lower.metrics, fg.validation_reference.metrics_lowercase, 1e-12, "FG lowercase")

    -- Explicit seed reproducibility, repetition, and noise variation checks.
    local noise_items = {
        { id = "noise-1", prompt = "a", target = "Alpha", mode = "plain" },
    }
    local noise_task = sm.eval.task({
        name = "fixture_fg_noise", formulation = "fg", model_phase = "post_training",
        splits = { validation = noise_items },
    })
    local function noise_forward(input_ids)
        local time = input_ids:shape()[2]
        return sm.zeros({ 1, time, 4 }, { device = device, dtype = "float32" })
    end
    local function noise_encode() return { 1 } end
    local function noise_decode(ids)
        local words = { "Alpha", "beta", "gamma", "delta" }
        return table.concat({ words[tonumber(ids[1])] }, "")
    end
    local seeds = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 }
    local noise_options = {
        split = "validation", forward = noise_forward, encode = noise_encode, decode = noise_decode,
        device = device, seeds = seeds,
        generation_options = { max_new_tokens = 1, do_sample = true, temperature = 1 },
    }
    local noise_report = sm.eval.evaluate(noise_task, noise_options)
    assert(#noise_report.runs == #seeds and #noise_report.settings.seeds == #seeds)
    assert(noise_report.metrics[1].count == #seeds)
    assert(#noise_report.seed_summary == 6, "seed summary must retain per-mode metric matrix")
    local exact_summary = noise_report.seed_summary[1]
    assert(exact_summary.metric == "exact_match" and exact_summary.mode == "all"
        and exact_summary.runs == #seeds)
    assert(exact_summary.mean > 0 and exact_summary.mean < 1,
        "seed fixture should exercise both matches and misses")
    assert(exact_summary.spread > 0, "sampling seeds must produce observable spread")
    local predictions = {}
    for index, run in ipairs(noise_report.runs) do
        assert(run.seed == seeds[index] and run.label == "seed:" .. seeds[index])
        predictions[run.seed] = run.items[1].prediction
    end
    local repeat_report = sm.eval.evaluate(noise_task, noise_options)
    assert(repeat_report.metrics[1].value == noise_report.metrics[1].value)
    assert(repeat_report.seed_summary[1].std == exact_summary.std)
    for index, run in ipairs(repeat_report.runs) do
        assert(run.items[1].prediction == predictions[run.seed], "same seed must reproduce output")
    end
    local single_report = sm.eval.evaluate(noise_task, {
        split = "validation", forward = noise_forward, encode = noise_encode, decode = noise_decode,
        device = device, seeds = { seeds[3] },
        generation_options = { max_new_tokens = 1, do_sample = true, temperature = 1 },
    })
    assert(single_report.runs[1].items[1].prediction == predictions[seeds[3]])
    check.fails("eval seeds require generation_options.do_sample = true", function()
        sm.eval.evaluate(noise_task, {
            split = "validation", forward = noise_forward, encode = noise_encode, decode = noise_decode,
            device = device, seeds = { 1 },
            generation_options = { max_new_tokens = 1, do_sample = false },
        })
    end)
    check.fails("eval seeds cannot be combined with generation_options.source", function()
        sm.eval.evaluate(noise_task, {
            split = "validation", forward = noise_forward, encode = noise_encode, decode = noise_decode,
            device = device, seeds = { 1 },
            generation_options = { max_new_tokens = 1, do_sample = true, source = sm.random.key(7) },
        })
    end)
    check.fails("eval free-form generation requires num_return_sequences = 1", function()
        sm.eval.evaluate(noise_task, {
            split = "validation", forward = noise_forward, encode = noise_encode, decode = noise_decode,
            device = device,
            generation_options = { max_new_tokens = 1, do_sample = false, num_return_sequences = 2 },
        })
    end)
    check.fails("eval generation_options requires max_new_tokens or max_length", function()
        sm.eval.evaluate(noise_task, {
            split = "validation", forward = noise_forward, encode = noise_encode, decode = noise_decode,
            device = device, generation_options = { do_sample = false },
        })
    end)

    -- Machine-readable reports round-trip through strict JSON.
    local encoded = sm.eval.report_json(cf_report)
    local decoded = sm.eval.report_decode(encoded)
    assert(decoded.schema == "snowmoon.eval.v1" and decoded.task.name == "fixture_cf")
    assert(type(decoded.split_fingerprint) == "string" and decoded.split_fingerprint ~= "")
    assert(type(decoded.settings.encoded_input_identity) == "string"
        and decoded.settings.encoded_input_identity ~= "")
    local needle = '"split_fingerprint":"' .. cf_report.split_fingerprint .. '"'
    local start = assert(encoded:find(needle, 1, true))
    local finish = start + #needle - 1
    local legacy_json
    if encoded:sub(start - 1, start - 1) == "," then
        legacy_json = encoded:sub(1, start - 2) .. encoded:sub(finish + 1)
    elseif encoded:sub(finish + 1, finish + 1) == "," then
        legacy_json = encoded:sub(1, start - 1) .. encoded:sub(finish + 2)
    else
        legacy_json = encoded:sub(1, start - 1) .. encoded:sub(finish + 1)
    end
    local legacy_decoded = sm.eval.report_decode(legacy_json)
    assert(legacy_decoded.split_fingerprint == nil)
    assert(sm.eval.report_json(legacy_decoded) == legacy_json)
    check.fails("without split_fingerprint", function() sm.eval.compare(legacy_decoded, cf_report) end)
    local id_task = sm.eval.task({ name = "identity_cf", formulation = "cf", model_phase = "base",
        splits = { validation = { { id = "one", prompt = "p", choices = { "a", "b" }, answer = 1 } } } })
    local function id_forward(input_ids)
        return sm.zeros({ 1, input_ids:shape()[2], 2 }, { device = device, dtype = "float32" })
    end
    local id_a = sm.eval.evaluate(id_task, { split = "validation", forward = id_forward,
        tokenize_choice = function(_, choice) return { 1 }, { choice == "a" and 1 or 2 } end,
        device = device, normalization = "char" })
    local id_b = sm.eval.evaluate(id_task, { split = "validation", forward = id_forward,
        tokenize_choice = function(_, choice) return { 1 }, { choice == "a" and 2 or 1 } end,
        device = device, normalization = "char" })
    check.fails("cannot compare eval reports with different settings", function()
        sm.eval.compare(id_a, id_b)
    end)
    local eos_a = sm.eval.evaluate(fg_task, { split = "validation", forward = fg_forward,
        encode = encode_fg, decode = decode_fg, device = device,
        generation_options = { max_new_tokens = fg.max_new_tokens, do_sample = false, eos_token_id = 1 } })
    local eos_b = sm.eval.evaluate(fg_task, { split = "validation", forward = fg_forward,
        encode = encode_fg, decode = decode_fg, device = device,
        generation_options = { max_new_tokens = fg.max_new_tokens, do_sample = false, eos_token_id = 2 } })
    check.fails("cannot compare eval reports with different settings", function()
        sm.eval.compare(eos_a, eos_b)
    end)
    check.fails("free-form eval reports without recipe_identity", function()
        sm.eval.compare(fg_report, fg_report)
    end)
    local function recipe_report(identity, decoder, suppress)
        return sm.eval.evaluate(fg_task, { split = "validation", forward = fg_forward, device = device,
            encode = encode_fg, decode = decoder, recipe_identity = identity,
            generation_options = { max_new_tokens = fg.max_new_tokens, do_sample = false,
                suppress_tokens = suppress } })
    end
    local recipe = recipe_report("fixture-decoder-v1", decode_fg)
    local roundtrip = sm.eval.report_decode(sm.eval.report_json(recipe))
    assert(sm.eval.compare(recipe, roundtrip).metric_count == #recipe.metrics)
    local other_decode = recipe_report("fixture-decoder-v2", function() return "different answer" end)
    check.fails("cannot compare eval reports with different settings", function()
        sm.eval.compare(recipe, other_decode)
    end)
    local suppressed = recipe_report("fixture-decoder-v1", decode_fg, { fg.vocab })
    check.fails("cannot compare eval reports with different settings", function()
        sm.eval.compare(recipe, suppressed)
    end)
    assert_metrics(decoded.metrics, fixture.validation_reference.metrics, 1e-10, "decoded CF")
    assert(sm.eval.report_json(decoded) == encoded, "report JSON must round-trip canonically")
    local noise_encoded = sm.eval.report_json(noise_report)
    local noise_decoded = sm.eval.report_decode(noise_encoded)
    assert(#noise_decoded.runs == #seeds and #noise_decoded.seed_summary == 6)
    assert(sm.eval.report_json(noise_decoded) == noise_encoded)

    -- Criteria validation with positive and negative controls from the fixture.
    for _, case in ipairs(fixture.diagnostics) do
        local result = sm.eval.diagnose(case.options)
        assert(result.metric == "accuracy")
        assert(result.passed == case.expected.passed, case.name .. " overall passed")
        assert(result.criteria.monotonicity.passed == case.expected.monotonicity,
            case.name .. " monotonicity")
        assert(result.criteria.low_noise.passed == case.expected.low_noise,
            case.name .. " low_noise")
        assert(result.criteria.above_random.passed == case.expected.above_random,
            case.name .. " above_random")
        assert(result.criteria.ranking_consistency.passed == case.expected.ranking_consistency,
            case.name .. " ranking_consistency")
        assert(sm.eval.report_decode ~= nil)
    end
    local noisy = sm.eval.diagnose(fixture.diagnostics[2].options)
    assert(noisy.criteria.low_noise.observed_max_spread > noisy.criteria.low_noise.threshold)
    assert(#noisy.criteria.low_noise.violations > 0)
    local at_random = sm.eval.diagnose(fixture.diagnostics[4].options)
    assert(at_random.criteria.above_random.approaches[2].passed == false)
    local flipped = sm.eval.diagnose(fixture.diagnostics[5].options)
    assert(#flipped.criteria.ranking_consistency.pairs[1].violations == 1)
    local sparse = sm.eval.diagnose({ metric = "accuracy", random_baseline = 0.2, max_seed_spread = 0.1,
        observations = { { approach = "a", step = 1, seed = 1, score = 0.5 } } })
    assert(sparse.passed == false and sparse.insufficient_observations == true
        and sparse.criteria.coverage.passed == false and #sparse.criteria.coverage.violations >= 2)
    local disjoint = sm.eval.diagnose({ metric = "accuracy", random_baseline = 0.2, max_seed_spread = 0.1,
        observations = {
            { approach = "a", step = 1, seed = 1, score = 0.5 },
            { approach = "b", step = 2, seed = 1, score = 0.6 },
        } })
    assert(disjoint.passed == false and disjoint.criteria.coverage.passed == false
        and disjoint.insufficient_observations == true)
    local disjoint_options = {
        metric = "accuracy", random_baseline = 0.2, max_seed_spread = 0.05,
        observations = {
            { approach = "a", step = 1, seed = 1, score = 0.5 },
            { approach = "a", step = 1, seed = 2, score = 0.51 },
            { approach = "a", step = 2, seed = 1, score = 0.6 },
            { approach = "a", step = 2, seed = 2, score = 0.61 },
            { approach = "b", step = 1, seed = 3, score = 0.4 },
            { approach = "b", step = 1, seed = 4, score = 0.41 },
            { approach = "b", step = 2, seed = 3, score = 0.45 },
            { approach = "b", step = 2, seed = 4, score = 0.46 },
        },
    }
    local disjoint_cohorts = sm.eval.diagnose(disjoint_options)
    assert(disjoint_cohorts.passed == false and disjoint_cohorts.criteria.coverage.passed == false
        and disjoint_cohorts.insufficient_observations == true)
    local independent_options = {}
    for key, value in pairs(disjoint_options) do independent_options[key] = value end
    independent_options.independent_cohorts = true
    local independent = sm.eval.diagnose(independent_options)
    assert(independent.passed == true and independent.criteria.coverage.independent_cohorts == true
        and independent.criteria.coverage.seed_cohort == nil)
    local registered_options = {
        metric = "accuracy", random_baseline = 0.2, max_seed_spread = 0.05,
        seed_cohort = { 1, 2 },
        observations = {
            { approach = "a", step = 1, seed = 1, score = 0.5 },
            { approach = "a", step = 1, seed = 2, score = 0.51 },
            { approach = "a", step = 2, seed = 1, score = 0.6 },
            { approach = "a", step = 2, seed = 2, score = 0.61 },
            { approach = "b", step = 1, seed = 1, score = 0.4 },
            { approach = "b", step = 1, seed = 2, score = 0.41 },
            { approach = "b", step = 2, seed = 1, score = 0.45 },
            { approach = "b", step = 2, seed = 2, score = 0.46 },
        },
    }
    local registered = sm.eval.diagnose(registered_options)
    assert(registered.passed == true and registered.criteria.coverage.seed_cohort_registered == true)
    registered_options.seed_cohort = { 1, 2, 3 }
    local missing_cohort = sm.eval.diagnose(registered_options)
    assert(missing_cohort.passed == false and missing_cohort.criteria.coverage.passed == false)
    check.fails("diagnose max_seed_spread is required", function()
        sm.eval.diagnose({ metric = "accuracy", random_baseline = 0.2, observations = {
            { approach = "a", step = 1, seed = 1, score = 0.5 },
        } })
    end)
    check.fails("duplicate diagnose observation", function()
        sm.eval.diagnose({ metric = "accuracy", random_baseline = 0.2, max_seed_spread = 0.1, observations = {
            { approach = "a", step = 1, seed = 1, score = 0.5 },
            { approach = "a", step = 1, seed = 1, score = 0.6 },
        } })
    end)

    -- Checkpoint comparison at equivalent decay stages preserves metric/mode deltas.
    local candidate_report = sm.eval.evaluate(cf_task, {
        split = "validation", forward = shifted_cf_forward, tokenize_choice = tokenize_choice,
        normalization = "char", device = device,
        provenance = { checkpoint = "ckpt-b", step = 200, decay_stage = "stable", decay_progress = 0 },
    })
    local alt_items = {}
    for index, item in ipairs(fixture.validation_items) do
        local copy = { id = item.id, prompt = item.prompt, mode = item.mode, answer = item.answer, choices = {} }
        for choice_index, choice in ipairs(item.choices) do copy.choices[choice_index] = choice end
        if index == 1 then
            copy.id = copy.id .. "-different"
            copy.answer = copy.answer % #copy.choices + 1
        end
        alt_items[index] = copy
    end
    local alt_task = sm.eval.task({ name = "fixture_cf", formulation = "cf", model_phase = "base",
        splits = { validation = alt_items } })
    local alt_report = sm.eval.evaluate(alt_task, {
        split = "validation", forward = cf_forward, tokenize_choice = tokenize_choice,
        normalization = "char", device = device, provenance = provenance,
    })
    check.fails("different evaluation split or item identity", function()
        sm.eval.compare(cf_report, alt_report)
    end)
    local comparison = sm.eval.compare(cf_report, candidate_report)
    assert(comparison.schema == "snowmoon.eval.compare.v1" and comparison.decay_equivalent == true)
    assert(comparison.split_fingerprint == cf_report.split_fingerprint)
    assert(comparison.metric_count == #cf_report.metrics)
    local has_delta, delta_map = false, {}
    for _, entry in ipairs(comparison.entries) do
        local key = entry.metric .. "/" .. entry.mode
        delta_map[key] = entry
        assert(math.abs(entry.delta - (entry.candidate - entry.reference)) < 1e-12)
        if math.abs(entry.delta) > 1e-9 then has_delta = true end
    end
    assert(has_delta, "candidate report must have a measurable delta")
    assert(delta_map["accuracy/all"] ~= nil and delta_map["accuracy/reasoning"] ~= nil)
    local progress_report = sm.eval.evaluate(cf_task, {
        split = "validation", forward = cf_forward, tokenize_choice = tokenize_choice,
        normalization = "char", device = device,
        provenance = { checkpoint = "ckpt-c", step = 201, decay_stage = "stable", decay_progress = 0.01 },
    })
    check.fails("cannot compare checkpoints at different decay progress", function()
        sm.eval.compare(cf_report, progress_report)
    end)
    local cooldown_report = sm.eval.evaluate(cf_task, {
        split = "validation", forward = cf_forward, tokenize_choice = tokenize_choice,
        normalization = "char", device = device,
        provenance = { checkpoint = "ckpt-d", step = 202, decay_stage = "cooldown", decay_progress = 0 },
    })
    check.fails("cannot compare checkpoints at different decay stages", function()
        sm.eval.compare(cf_report, cooldown_report)
    end)
    local no_decay = sm.eval.evaluate(cf_task, {
        split = "validation", forward = cf_forward, tokenize_choice = tokenize_choice,
        normalization = "char", device = device,
    })
    check.fails("missing decay_stage provenance for checkpoint comparison", function()
        sm.eval.compare(cf_report, no_decay)
    end)
    local bad_settings = sm.eval.evaluate(cf_task, {
        split = "validation", forward = cf_forward, tokenize_choice = tokenize_choice,
        normalization = "token", device = device, provenance = provenance,
    })
    check.fails("cannot compare eval reports with different settings", function()
        sm.eval.compare(cf_report, bad_settings)
    end)
    local other_phase_task = sm.eval.task({
        name = "fixture_cf", formulation = "cf", model_phase = "post_training",
        splits = { validation = fixture.validation_items },
    })
    local other_phase = sm.eval.evaluate(other_phase_task, {
        split = "validation", forward = cf_forward, tokenize_choice = tokenize_choice,
        normalization = "char", device = device, provenance = provenance,
    })
    check.fails("cannot compare eval reports with different task model_phase", function()
        sm.eval.compare(cf_report, other_phase)
    end)
    local short_fg = sm.eval.evaluate(fg_task, {
        split = "validation", forward = fg_forward, encode = encode_fg, decode = decode_fg,
        device = device, generation_options = { max_new_tokens = 2, do_sample = false },
    })
    check.fails("cannot compare eval reports with different settings", function()
        sm.eval.compare(fg_report, short_fg)
    end)
    local base_ruler_task = sm.eval.task({
        name = "fixture_cf_long", formulation = "cf", model_phase = "base",
        long_context = "ruler_style", splits = { validation = fixture.validation_items },
    })
    local base_ruler = sm.eval.evaluate(base_ruler_task, {
        split = "validation", forward = cf_forward, tokenize_choice = tokenize_choice,
        normalization = "char", device = device,
    })
    assert(base_ruler.task.model_phase == "base" and base_ruler.task.long_context == "ruler_style")
    local sft_task = sm.eval.task({
        name = "fixture_cf_sft", formulation = "cf", model_phase = "post_training",
        long_context = "after_sft", splits = { validation = fixture.validation_items },
    })
    local sft = sm.eval.evaluate(sft_task, {
        split = "validation", forward = cf_forward, tokenize_choice = tokenize_choice,
        normalization = "char", device = device,
    })
    assert(sft.task.model_phase == "post_training" and sft.task.long_context == "after_sft")
    local plain_base_task = sm.eval.task({
        name = "fixture_cf_long", formulation = "cf", model_phase = "base",
        splits = { validation = fixture.validation_items },
    })
    local plain_base = sm.eval.evaluate(plain_base_task, {
        split = "validation", forward = cf_forward, tokenize_choice = tokenize_choice,
        normalization = "char", device = device,
    })
    check.fails("cannot compare eval reports with different task long_context", function()
        sm.eval.compare(base_ruler, plain_base)
    end)

    print(("PASS %s evaluation harness reference scoring, held-out/decontamination, seeds, criteria, JSON, and checkpoint comparison"):format(device))
end
