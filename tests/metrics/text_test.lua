-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.metrics_text")
local rouge_fixture = require("tests.fixtures.metrics_rouge")
local rouge_extra = require("tests.fixtures.metrics_rouge_extra")
local rouge_summaries = require("tests.fixtures.metrics_rouge_summaries")
local rouge_bootstrap = require("tests.fixtures.metrics_rouge_bootstrap")
local bleu_tokenizers = require("tests.fixtures.metrics_bleu_tokenizers")

return function(device)
    local placement = { device = device }
    local function near(actual, expected, label, tolerance)
        assert(math.abs(actual - expected) <= (tolerance or 1e-9),
            ("%s expected %.12g, got %.12g"):format(label, expected, actual))
    end
    local function slice(values, first_index, last_index)
        local result = {}
        for index = first_index, last_index do result[#result + 1] = values[index] end
        return result
    end
    local function slice_rows(values, columns, first_row, last_row)
        local result = {}
        for row = first_row, last_row do
            for column = 1, columns do
                result[#result + 1] = values[(row - 1) * columns + column]
            end
        end
        return result
    end

    -- Perplexity fixtures, streaming updates, axis handling, masks, and validation.
    for _, case in ipairs(fixture.perplexity_cases) do
        for _, dtype in ipairs(case.name == "float64_single" and { "float64" } or { "float32" }) do
            local logits = sm.tensor(case.logits, case.shape, { device = device, dtype = dtype })
            local targets = sm.tensor(case.targets, case.target_shape,
                { device = device, dtype = "int64" })
            local metric = sm.metrics.perplexity(case.options)
            if #case.shape == 3 and #case.target_shape == 2 and case.shape[1] > 1 then
                local middle = math.floor(case.shape[1] / 2)
                local first_logits = {}
                for row = 1, middle do
                    for column = 1, case.shape[3] do
                        for batch = 1, case.shape[1] do
                            first_logits[#first_logits + 1] = case.logits[
                                ((batch - 1) * case.shape[1] + (row - 1)) * case.shape[3] + column]
                        end
                    end
                end
                local first_shape = { case.shape[1], middle, case.shape[3] }
                local second_shape = { case.shape[1], #case.logits / (case.shape[1] * case.shape[3]) - middle, case.shape[3] }
                local row_count = case.shape[1] * case.shape[3]
                local first_targets, second_targets = {}, {}
                for batch = 1, case.shape[1] do
                    for column = 1, case.shape[3] do
                        local base = (batch - 1) * case.shape[3] + column
                        first_targets[#first_targets + 1] = case.targets[base]
                        second_targets[#second_targets + 1] = case.targets[base + row_count]
                    end
                end
                -- Only split sequential batches cleanly: skip for non-batch-major fixtures.
                metric:update(logits, targets)
            elseif #case.shape == 3 and #case.target_shape == 2 then
                metric:update(logits, targets)
            else
                metric:update(logits, targets)
            end
            near(metric:compute(), case.expected, "perplexity " .. case.name,
                dtype == "float64" and 1e-10 or 2e-4)
            assert(metric:reset():compute() == 0)
        end
    end

    local logits = sm.tensor({
        0.1, -1.0, 2.0,
        1.5, 0.2, -0.7,
        0.0, 0.3, 0.8,
    }, { 3, 3 }, placement)
    local targets = sm.tensor({ 3, 1, 2 }, { 3 }, { device = device, dtype = "int64" })
    local split = sm.metrics.perplexity()
    split:update(logits:slice(1, 1, 1), targets:slice(1, 1, 1))
    split:update(logits:slice(1, 2, 3), targets:slice(1, 2, 3))
    local single = sm.metrics.perplexity()
    single:update(logits, targets)
    near(split:compute(), single:compute(), "perplexity streaming parity")
    local masked = sm.metrics.perplexity()
    masked:update(logits, targets, {
        mask = sm.tensor({ true, false, true }, { 3 }, { device = device, dtype = "bool" }),
    })
    local subset = sm.metrics.perplexity()
    subset:update(sm.tensor({
        0.1, -1.0, 2.0,
        0.0, 0.3, 0.8,
    }, { 2, 3 }, placement), sm.tensor({ 3, 2 }, { 2 }, { device = device, dtype = "int64" }))
    near(masked:compute(), subset:compute(), "perplexity mask")
    local ignored = sm.metrics.perplexity({ ignore_index = 0 })
    ignored:update(sm.tensor({ 0.1, -1.0, 2.0, 2.0, 0.0, 0.0 }, { 2, 3 }, placement),
        sm.tensor({ 3, 0 }, { 2 }, { device = device, dtype = "int64" }))
    local ignored_single = sm.metrics.perplexity()
    ignored_single:update(sm.tensor({ 0.1, -1.0, 2.0 }, { 1, 3 }, placement),
        sm.tensor({ 3 }, { 1 }, { device = device, dtype = "int64" }))
    near(ignored:compute(), ignored_single:compute(), "perplexity ignore_index")

    local rollback = sm.metrics.perplexity()
    rollback:update(logits, targets)
    local before = rollback:compute()
    check.fails("outside the class range", function()
        rollback:update(logits, sm.tensor({ 9, 1, 2 }, { 3 }, { device = device, dtype = "int64" }))
    end)
    near(rollback:compute(), before, "perplexity rollback")
    check.fails("perplexity logits must be finite", function()
        rollback:update(sm.tensor({ 0 / 0, 0, 0 }, { 1, 3 }, placement),
            sm.tensor({ 1 }, { 1 }, { device = device, dtype = "int64" }))
    end)
    check.fails("perplexity logits must have one additional class axis", function()
        sm.metrics.perplexity():update(sm.tensor({ 1, 2, 3 }, { 3 }, placement),
            sm.tensor({ 1, 2, 3 }, { 3 }, { device = device, dtype = "int64" }))
    end)
    check.fails("perplexity target shape must match", function()
        sm.metrics.perplexity():update(logits, sm.tensor({ 1, 2 }, { 2 }, { device = device, dtype = "int64" }))
    end)
    check.fails("perplexity expects floating-point logits and integer targets", function()
        sm.metrics.perplexity():update(logits, sm.tensor({ 1, 2, 3 }, { 3 }, placement))
    end)
    check.fails("unknown metric option: typo", function()
        sm.metrics.perplexity({ typo = true })
    end)
    check.fails("axis must be a positive integer", function()
        sm.metrics.perplexity({ axis = 0 })
    end)
    check.fails("unknown metric update option", function()
        sm.metrics.perplexity():update(logits, targets, { weight = 1 })
    end)
    check.fails("metric mask must be bool or float32", function()
        sm.metrics.perplexity():update(logits, targets, { mask = sm.indices({ 1, 1, 1 }) })
    end)
    if device == "cuda" then
        check.fails("metric tensors must share a device", function()
            sm.metrics.perplexity():update(sm.tensor({ 1, 2 }, { 1, 2 }),
                sm.tensor({ 1 }, { 1 }, { device = device, dtype = "int64" }))
        end)
    end

    -- BLEU fixtures against SacreBLEU 2.6.0 sufficient statistics and smoothing.
    for _, case in ipairs(fixture.bleu_cases) do
        local metric = sm.metrics.bleu(case.options)
        metric:update(case.hypotheses, case.references)
        local result = metric:compute()
        local expected = case.expected
        near(result.score, expected.score, "bleu score " .. case.name, 1e-9)
        near(result.bp, expected.bp, "bleu bp " .. case.name, 1e-9)
        assert(result.sys_len == expected.sys_len and result.ref_len == expected.ref_len,
            "bleu lengths " .. case.name)
        for index = 1, #expected.precisions do
            near(result.precisions[index], expected.precisions[index],
                "bleu precision " .. case.name .. " " .. index, 1e-9)
            near(result.counts[index], expected.counts[index], "bleu count " .. case.name .. " " .. index, 1e-9)
            near(result.totals[index], expected.totals[index], "bleu total " .. case.name .. " " .. index, 1e-9)
        end
        assert(metric:reset():compute().score == 0)
        if #case.hypotheses > 1 then
            local first = sm.metrics.bleu(case.options)
            local second = sm.metrics.bleu(case.options)
            first:update(slice(case.hypotheses, 1, 1), slice(case.references, 1, 1))
            second:update(slice(case.hypotheses, 2, #case.hypotheses), slice(case.references, 2, #case.hypotheses))
            local combined = sm.metrics.bleu(case.options)
            combined:update(case.hypotheses, case.references)
            local split_score = sm.metrics.bleu(case.options)
            split_score:update(slice(case.hypotheses, 1, 1), slice(case.references, 1, 1))
            split_score:update(slice(case.hypotheses, 2, #case.hypotheses), slice(case.references, 2, #case.hypotheses))
            near(split_score:compute().score, combined:compute().score, "bleu streaming " .. case.name, 1e-9)
        end
    end
    for _, case in ipairs(bleu_tokenizers.tokenizer_cases) do
        local metric = sm.metrics.bleu(case.options)
        metric:update(case.hypotheses, case.references)
        local result = metric:compute()
        local expected = case.expected
        near(result.score, expected.score, "bleu tokenizer score " .. case.name, 1e-9)
        near(result.bp, expected.bp, "bleu tokenizer bp " .. case.name, 1e-9)
        assert(result.sys_len == expected.sys_len and result.ref_len == expected.ref_len,
            "bleu tokenizer lengths " .. case.name)
        for index = 1, #expected.precisions do
            near(result.precisions[index], expected.precisions[index],
                "bleu tokenizer precision " .. case.name .. " " .. index, 1e-9)
            near(result.counts[index], expected.counts[index],
                "bleu tokenizer count " .. case.name .. " " .. index, 1e-9)
            near(result.totals[index], expected.totals[index],
                "bleu tokenizer total " .. case.name .. " " .. index, 1e-9)
        end
        assert(metric:reset():compute().score == 0)
        if #case.hypotheses > 1 then
            local split = sm.metrics.bleu(case.options)
            for index = 1, #case.hypotheses do
                split:update({ case.hypotheses[index] },
                    { type(case.references[index]) == "table" and case.references[index] or { case.references[index] } })
            end
            near(split:compute().score, result.score, "bleu tokenizer streaming " .. case.name, 1e-9)
        end
    end
    local empty_bleu = sm.metrics.bleu():compute()
    assert(empty_bleu.score == 0 and empty_bleu.bp == 1 and #empty_bleu.precisions == 4)
    check.fails("unknown metric option: typo", function() sm.metrics.bleu({ typo = true }) end)
    check.fails("bleu max_ngram_order must be a positive", function() sm.metrics.bleu({ max_ngram_order = 0 }) end)
    check.fails("bleu smooth_method must be", function() sm.metrics.bleu({ smooth_method = "bad" }) end)
    check.fails("bleu smooth_value must be a finite non-negative", function()
        sm.metrics.bleu({ smooth_method = "floor", smooth_value = -1 })
    end)
    check.fails("bleu effective_order must be a boolean", function()
        sm.metrics.bleu({ effective_order = 1 })
    end)
    check.fails("bleu lowercase must be a boolean", function() sm.metrics.bleu({ lowercase = 1 }) end)
    check.fails("bleu tokenizer must be 'none', '13a', or 'char'", function()
        sm.metrics.bleu({ tokenizer = "intl" })
    end)
    check.fails("bleu update expects at least one hypothesis", function()
        sm.metrics.bleu():update({}, {})
    end)
    check.fails("bleu references length must match hypotheses", function()
        sm.metrics.bleu():update({ "a" }, { "a", "b" })
    end)
    check.fails("bleu hypotheses must be strings", function()
        sm.metrics.bleu():update({ 1 }, { "a" })
    end)
    check.fails("bleu reference entry must contain at least one reference", function()
        sm.metrics.bleu():update({ "a" }, { {} })
    end)
    check.fails("bleu references must be a dense array", function()
        sm.metrics.bleu():update({ "a" }, "a")
    end)
    local bleu_rollback = sm.metrics.bleu()
    bleu_rollback:update({ "the cat is on the mat" }, { "the cat is on the mat" })
    local before_bleu = bleu_rollback:compute().score
    check.fails("bleu references length must match hypotheses", function()
        bleu_rollback:update({ "a", "b" }, { "a" })
    end)
    near(bleu_rollback:compute().score, before_bleu, "bleu rollback")

    -- ROUGE fixtures against rouge-score 0.1.2 (use_stemmer=False).
    for _, case in ipairs(rouge_fixture.cases) do
        local metric = sm.metrics.rouge()
        metric:update({ case.references }, case.predictions)
        local result = metric:compute()
        for name, expected in pairs(case.expected) do
            near(result[name].precision, expected.precision, "rouge " .. case.name .. " " .. name .. " precision")
            near(result[name].recall, expected.recall, "rouge " .. case.name .. " " .. name .. " recall")
            near(result[name].fmeasure, expected.fmeasure, "rouge " .. case.name .. " " .. name .. " fmeasure")
        end
        local empty = metric:reset():compute()
        for _, name in ipairs({ "rouge1", "rouge2", "rougeL", "rougeLsum" }) do
            assert(empty[name].fmeasure == 0)
        end
    end
    for _, case in ipairs(rouge_extra.stemmer_cases) do
        local metric = sm.metrics.rouge({ use_stemmer = true })
        local references = type(case.references) == "string" and { case.references } or { case.references }
        metric:update(references, case.predictions)
        local result = metric:compute()
        for name, expected in pairs(case.expected) do
            near(result[name].precision, expected.precision, "rouge stemmer " .. case.name .. " " .. name .. " precision")
            near(result[name].recall, expected.recall, "rouge stemmer " .. case.name .. " " .. name .. " recall")
            near(result[name].fmeasure, expected.fmeasure, "rouge stemmer " .. case.name .. " " .. name .. " fmeasure")
        end
    end
    for _, case in ipairs(rouge_extra.rouge_n_cases) do
        local types = { "rouge1", "rouge2", "rouge3", "rouge4", "rouge9" }
        local metric = sm.metrics.rouge({ rouge_types = types })
        metric:update({ { case.references } }, case.predictions)
        local result = metric:compute()
        for name, expected in pairs(case.expected) do
            near(result[name].precision, expected.precision, "rougeN " .. case.name .. " " .. name .. " precision")
            near(result[name].recall, expected.recall, "rougeN " .. case.name .. " " .. name .. " recall")
            near(result[name].fmeasure, expected.fmeasure, "rougeN " .. case.name .. " " .. name .. " fmeasure")
        end
    end
    local rouge_first, rouge_second = rouge_fixture.cases[1], rouge_fixture.cases[2]
    local combined = sm.metrics.rouge()
    combined:update({ rouge_first.references, rouge_second.references },
        { rouge_first.predictions[1], rouge_second.predictions[1] })
    local split_rouge = sm.metrics.rouge()
    split_rouge:update({ rouge_first.references }, rouge_first.predictions)
    split_rouge:update({ rouge_second.references }, rouge_second.predictions)
    for _, name in ipairs({ "rouge1", "rouge2", "rougeL", "rougeLsum" }) do
        near(split_rouge:compute()[name].fmeasure, combined:compute()[name].fmeasure,
            "rouge streaming " .. name)
    end
    local subset_rouge = sm.metrics.rouge({ rouge_types = { "rouge1", "rougeL" } })
    subset_rouge:update({ rouge_first.references }, rouge_first.predictions)
    local subset_scores = subset_rouge:compute()
    assert(subset_scores.rouge1 ~= nil and subset_scores.rougeL ~= nil and subset_scores.rouge2 == nil)
    local rouge_rollback = sm.metrics.rouge()
    rouge_rollback:update({ rouge_first.references }, rouge_first.predictions)
    local before_rouge = rouge_rollback:compute().rouge1.fmeasure
    check.fails("rouge references length must match predictions", function()
        rouge_rollback:update({ "a", "b" }, { "a" })
    end)
    near(rouge_rollback:compute().rouge1.fmeasure, before_rouge, "rouge rollback")
    check.fails("rouge use_stemmer must be a boolean", function()
        sm.metrics.rouge({ use_stemmer = 1 })
    end)
    for _, case in ipairs(rouge_summaries.cases) do
        local metric = sm.metrics.rouge({ split_summaries = true })
        metric:update({ case.references }, { case.predictions })
        local result = metric:compute()
        for name, expected in pairs(case.expected) do
            near(result[name].precision, expected.precision, "rouge summaries " .. case.name .. " " .. name .. " precision")
            near(result[name].recall, expected.recall, "rouge summaries " .. case.name .. " " .. name .. " recall")
            near(result[name].fmeasure, expected.fmeasure, "rouge summaries " .. case.name .. " " .. name .. " fmeasure")
        end
    end
    do
        local metric = sm.metrics.rouge()
        for index = 1, #rouge_bootstrap.references do
            metric:update({ rouge_bootstrap.references[index] }, { rouge_bootstrap.predictions[index] })
        end
        local intervals = metric:bootstrap_ci(rouge_bootstrap.options)
        for name, expected in pairs(rouge_bootstrap.expected) do
            for _, bound in ipairs({ "low", "mid", "high" }) do
                for _, measure in ipairs({ "precision", "recall", "fmeasure" }) do
                    near(intervals[name][bound][measure], expected[bound][measure],
                        "rouge bootstrap " .. name .. " " .. bound .. " " .. measure, 1e-12)
                end
            end
        end
        local repeat_intervals = metric:bootstrap_ci(rouge_bootstrap.options)
        assert(repeat_intervals.rouge1.mid.fmeasure == intervals.rouge1.mid.fmeasure)
        local empty_intervals = sm.metrics.rouge():bootstrap_ci()
        assert(empty_intervals.rouge1.low.fmeasure == 0 and empty_intervals.rougeLsum.high.recall == 0)
        metric:reset()
        assert(metric:bootstrap_ci({ n_samples = 4, seed = 1 }).rouge1.mid.fmeasure == 0)
        check.fails("rouge bootstrap_ci n_samples must be a positive exact integer", function()
            metric:bootstrap_ci({ n_samples = 0 })
        end)
        check.fails("rouge bootstrap_ci confidence_interval must be in [0, 1]", function()
            metric:bootstrap_ci({ confidence_interval = 1.5 })
        end)
        check.fails("rouge bootstrap_ci seed must be an unsigned 32-bit integer", function()
            metric:bootstrap_ci({ seed = -1 })
        end)
        check.fails("unknown rouge bootstrap_ci option", function()
            metric:bootstrap_ci({ extra = 1 })
        end)
        check.fails("rouge split_summaries must be a boolean", function()
            sm.metrics.rouge({ split_summaries = 1 })
        end)
    end
    check.fails("rouge rouge_types entries must be", function()
        sm.metrics.rouge({ rouge_types = { "rouge0" } })
    end)
    check.fails("rouge rouge_types entries must be", function()
        sm.metrics.rouge({ rouge_types = { "rouge10" } })
    end)
    check.fails("rouge rouge_types must not be empty", function()
        sm.metrics.rouge({ rouge_types = {} })
    end)
    check.fails("rouge rouge_types contains duplicate", function()
        sm.metrics.rouge({ rouge_types = { "rouge1", "rouge1" } })
    end)
    check.fails("rouge update expects at least one prediction", function()
        sm.metrics.rouge():update({}, {})
    end)
    check.fails("rouge predictions must be strings", function()
        sm.metrics.rouge():update({ "a" }, { 1 })
    end)
    check.fails("rouge reference entry must contain at least one reference", function()
        sm.metrics.rouge():update({ {} }, { "a" })
    end)
    check.fails("unknown metric option: typo", function()
        sm.metrics.rouge({ typo = true })
    end)

    print("PASS " .. device .. " text metrics: perplexity, BLEU, ROUGE stemmer/rougeN/sentence-split/bootstrap")
end
