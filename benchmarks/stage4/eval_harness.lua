-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Stage 4 PB1 evaluation harness workload.
-- Usage: luajit benchmarks/stage4/eval_harness.lua [cpu|cuda]

local sm = require("snowmoon")
local fixture = require("tests.fixtures.eval_harness")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")

local cf_vocab = fixture.cf_vocab
local char_ids = {}
for index = 1, #fixture.cf_alphabet do char_ids[fixture.cf_alphabet:sub(index, index)] = index end
local function encode_cf(text)
    local ids = {}
    for index = 1, #text do
        ids[index] = assert(char_ids[text:sub(index, index)], "fixture alphabet mismatch")
    end
    return ids
end
local function tokenize_choice(prompt, choice) return encode_cf(prompt), encode_cf(choice) end
local function sequence_key(ids)
    local parts = {}
    for index = 1, #ids do parts[index] = tostring(ids[index]) end
    return table.concat(parts, ",")
end
local lookup = {}
for _, sequence in ipairs(fixture.sequences) do lookup[sequence_key(sequence.ids)] = sequence end
local function cf_forward(input_ids)
    local row = input_ids:to_table()[1]
    local ids = {}
    for index = 1, #row do ids[index] = tonumber(row[index]) end
    local sequence = assert(lookup[sequence_key(ids)], "missing fixture sequence logits")
    return sm.tensor(sequence.logits, sequence.shape, { device = device, dtype = "float32" })
end

local function metrics_map(metrics)
    local map = {}
    for _, entry in ipairs(metrics) do map[entry.metric .. "/" .. entry.mode] = entry end
    return map
end
local max_error = 0
local function check_close(actual, expected, label)
    local error = math.abs(actual - expected)
    if error > max_error then max_error = error end
    assert(error <= 1e-9, ("%s: expected %.12g got %.12g"):format(label, expected, actual))
end
local function check_metrics(actual, expected, label)
    local map = metrics_map(actual)
    local expected_map = metrics_map(expected)
    for key, expected_entry in pairs(expected_map) do
        local actual_entry = assert(map[key], label .. " missing " .. key)
        assert(actual_entry.count == expected_entry.count, label .. " count " .. key)
        check_close(actual_entry.value, expected_entry.value, label .. " " .. key)
    end
    for key in pairs(map) do assert(expected_map[key] ~= nil, label .. " extra " .. key) end
end

local provenance = { checkpoint = "bench-a", step = 100, decay_stage = "stable", decay_progress = 0 }
local cf_task = sm.eval.task({
    name = "fixture_cf", formulation = "cf", model_phase = "base",
    splits = { train = fixture.train_items, validation = fixture.validation_items,
        test = fixture.test_items },
})
local cf_report = sm.eval.evaluate(cf_task, {
    split = "validation", forward = cf_forward, tokenize_choice = tokenize_choice,
    normalization = "char", device = device, provenance = provenance,
})
local cf_reference = fixture.validation_reference
for index, expected in ipairs(cf_reference.items) do
    local actual = cf_report.runs[1].items[index]
    assert(actual.predicted_choice == expected.predicted_choice
        and actual.predicted_raw_choice == expected.predicted_raw_choice
        and actual.correct == expected.correct and actual.raw_correct == expected.raw_correct)
    check_close(actual.gold_logprob, expected.gold_logprob, actual.id .. " gold_logprob")
    check_close(actual.gold_score, expected.gold_score, actual.id .. " gold_score")
    check_close(actual.gold_probability, expected.gold_probability, actual.id .. " gold_probability")
    check_close(actual.gold_log_loss, expected.gold_log_loss, actual.id .. " gold_log_loss")
    for choice = 1, #expected.choices do
        check_close(actual.choice_logprobs[choice], expected.choice_logprobs[choice],
            actual.id .. " logprob")
        check_close(actual.choice_scores[choice], expected.choice_scores[choice],
            actual.id .. " score")
        check_close(actual.choice_probabilities[choice], expected.choice_probabilities[choice],
            actual.id .. " probability")
    end
end
check_metrics(cf_report.metrics, cf_reference.metrics, "CF metrics")
assert(#cf_report.metrics == 15, "CF metric/mode matrix row count")

local fg = fixture.fg
local function encode_fg(prompt)
    local ids = {}
    for index = 1, #prompt do ids[index] = ((prompt:byte(index) - 97) % 8) + 1 end
    return ids
end
local function decode_fg(ids)
    local words = {}
    for index = 1, #ids do words[index] = assert(fg.tokens[tonumber(ids[index])]) end
    return table.concat(words, " ")
end
local function fg_forward(input_ids)
    local raw = input_ids:to_table()[1]
    local values, prefix = {}, 0
    for t = 1, #raw do
        prefix = prefix + tonumber(raw[t])
        for token = 1, fg.vocab do
            values[#values + 1] = ((prefix * 5 + t * 7 + token * 11) % 23) / 4 - 2.5
        end
    end
    return sm.tensor(values, { 1, #raw, fg.vocab }, { device = device, dtype = "float32" })
end
local fg_task = sm.eval.task({
    name = "fixture_fg", formulation = "fg", model_phase = "post_training",
    splits = { validation = fg.validation_items, test = fg.test_items },
})
local fg_report = sm.eval.evaluate(fg_task, {
    split = "validation", forward = fg_forward, encode = encode_fg, decode = decode_fg,
    device = device, provenance = provenance,
    generation_options = { max_new_tokens = fg.max_new_tokens, do_sample = false },
})
for index, expected in ipairs(fg.validation_reference.items) do
    local actual = fg_report.runs[1].items[index]
    assert(actual.prediction == expected.prediction and actual.correct == expected.correct
        and actual.normalized_correct == expected.normalized_correct, actual.id .. " generation")
end
check_metrics(fg_report.metrics, fg.validation_reference.metrics, "FG metrics")
assert(#fg_report.metrics == 9, "FG metric/mode matrix row count")
for _, entry in ipairs(cf_report.metrics) do
    print(("STAGE4 eval_harness_metric task=fixture_cf metric=%s mode=%s value=%.12g count=%d")
        :format(entry.metric, entry.mode, entry.value, entry.count))
end
for _, entry in ipairs(fg_report.metrics) do
    print(("STAGE4 eval_harness_metric task=fixture_fg metric=%s mode=%s value=%.12g count=%d")
        :format(entry.metric, entry.mode, entry.value, entry.count))
end

-- Positive and negative criteria controls.
local monotonicity_passed, low_noise_passed, above_random_passed, ranking_passed = true, true, true, true
for _, case in ipairs(fixture.diagnostics) do
    local result = sm.eval.diagnose(case.options)
    assert(result.criteria.monotonicity.passed == case.expected.monotonicity, case.name)
    assert(result.criteria.low_noise.passed == case.expected.low_noise, case.name)
    assert(result.criteria.above_random.passed == case.expected.above_random, case.name)
    assert(result.criteria.ranking_consistency.passed == case.expected.ranking_consistency, case.name)
    assert(result.passed == case.expected.passed, case.name)
end
local noisy = sm.eval.diagnose(fixture.diagnostics[2].options)
low_noise_passed = noisy.criteria.low_noise.passed == false
    and noisy.criteria.low_noise.observed_max_spread > noisy.criteria.low_noise.threshold
local good = sm.eval.diagnose(fixture.diagnostics[1].options)
monotonicity_passed = good.criteria.monotonicity.passed
low_noise_passed = low_noise_passed and good.criteria.low_noise.passed
above_random_passed = good.criteria.above_random.passed
    and sm.eval.diagnose(fixture.diagnostics[4].options).criteria.above_random.passed == false
ranking_passed = good.criteria.ranking_consistency.passed
    and sm.eval.diagnose(fixture.diagnostics[5].options).criteria.ranking_consistency.passed == false

-- Contaminated prompt negative control and final-test separation.
local contaminated_train = {
    { id = "poison", prompt = "preface words " .. fixture.validation_items[1].prompt,
        choices = fixture.validation_items[1].choices, answer = 1, mode = "plain" },
}
local contaminated_ok = not pcall(function()
    sm.eval.task({ name = "poison_task", formulation = "cf", model_phase = "base",
        splits = { train = contaminated_train, validation = fixture.validation_items } })
end)
assert(contaminated_ok, "contaminated prompt was not rejected")
local final_gate_ok = not pcall(function()
    sm.eval.evaluate(cf_task, { split = "test", forward = cf_forward,
        tokenize_choice = tokenize_choice, device = device })
end)
assert(final_gate_ok, "held-out final test split was not gated")

-- Equivalent decay-stage checkpoint comparison and mismatch guard.
local candidate_report = sm.eval.evaluate(cf_task, {
    split = "validation", forward = cf_forward, tokenize_choice = tokenize_choice,
    normalization = "char", device = device,
    provenance = { checkpoint = "bench-b", step = 200, decay_stage = "stable", decay_progress = 0 },
})
local comparison = sm.eval.compare(cf_report, candidate_report)
assert(comparison.metric_count == #cf_report.metrics and comparison.decay_equivalent == true)
local decay_mismatch = sm.eval.evaluate(cf_task, {
    split = "validation", forward = cf_forward, tokenize_choice = tokenize_choice,
    normalization = "char", device = device,
    provenance = { checkpoint = "bench-c", step = 300, decay_stage = "cooldown", decay_progress = 0 },
})
local decay_guard_ok = not pcall(function() sm.eval.compare(cf_report, decay_mismatch) end)
assert(decay_guard_ok, "different decay stage comparison was not rejected")

-- Seed reproducibility and noise variation checks.
local noise_task = sm.eval.task({
    name = "fixture_noise", formulation = "fg", model_phase = "post_training",
    splits = { validation = { { id = "noise-1", prompt = "a", target = "Alpha", mode = "plain" } } },
})
local function noise_forward(input_ids)
    return sm.zeros({ 1, input_ids:shape()[2], 4 }, { device = device, dtype = "float32" })
end
local function noise_decode(ids)
    local words = { "Alpha", "beta", "gamma", "delta" }
    return words[tonumber(ids[1])]
end
local seeds = {}
for seed = 1, 16 do seeds[seed] = seed end
local noise_options = {
    split = "validation", forward = noise_forward, encode = function() return { 1 } end,
    decode = noise_decode, device = device, seeds = seeds,
    generation_options = { max_new_tokens = 1, do_sample = true, temperature = 1 },
}
local noise_report = sm.eval.evaluate(noise_task, noise_options)
local repeat_report = sm.eval.evaluate(noise_task, noise_options)
local seed_reproducible = #noise_report.runs == #seeds
    and noise_report.metrics[1].count == #seeds
    and noise_report.seed_summary[1].spread > 0
    and noise_report.seed_summary[1].mean > 0 and noise_report.seed_summary[1].mean < 1
for index, run in ipairs(noise_report.runs) do
    assert(run.items[1].prediction == repeat_report.runs[index].items[1].prediction)
end
assert(seed_reproducible, "seed reproducibility/noise checks failed")

-- Machine-readable report round-trip.
assert(sm.eval.report_json(sm.eval.report_decode(sm.eval.report_json(fg_report)))
    == sm.eval.report_json(fg_report))

print(("STAGE4 eval_harness_result passed=true tolerance=1e-9 reference_error=%.12g "
    .. "reference_passed=true metric_mode_matrix_passed=true monotonicity_passed=%s "
    .. "low_noise_passed=%s above_random_passed=%s ranking_consistency_passed=%s "
    .. "contaminated_negative_passed=%s final_gate_passed=%s decay_guard_passed=%s "
    .. "seed_reproducibility_passed=%s report_json_passed=true")
    :format(max_error, tostring(monotonicity_passed), tostring(low_noise_passed),
        tostring(above_random_passed), tostring(ranking_passed), tostring(contaminated_ok),
        tostring(final_gate_ok), tostring(decay_guard_ok), tostring(seed_reproducible)))
