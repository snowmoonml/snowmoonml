-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")

local dataset = {}

local split_order = { "train", "validation", "test" }
local split_names = { train = true, validation = true, test = true }
local formulations = { cf = true, mcf = true, probability = true, fg = true }
local phases = { base = true, post_training = true }
local context_kinds = { none = true, ruler_style = true, after_sft = true }

local function dense_array(value, label, allow_empty)
    assert(type(value) == "table", label .. " must be a dense array")
    local length = #value
    for key in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key <= length and key % 1 == 0,
            label .. " must be a dense array")
    end
    assert(allow_empty or length > 0, label .. " must be non-empty")
    return length
end

local function exact_integer(value, label, minimum)
    assert(type(value) == "number" and value == value and value < 2^53
        and value == math.floor(value) and value >= minimum,
        label .. " must be an exact integer >= " .. tostring(minimum))
    return value
end

local function normalized_words(text)
    local words = {}
    for word in text:lower():gmatch("%S+") do words[#words + 1] = word end
    return words
end

function dataset.normalize_text(text)
    assert(type(text) == "string", "evaluation text must be a string")
    return table.concat(normalized_words(text), " ")
end

local function ngrams_from_words(words, n)
    local result = {}
    for start = 1, #words - n + 1 do
        local parts = {}
        for offset = 0, n - 1 do parts[offset + 1] = words[start + offset] end
        result[#result + 1] = table.concat(parts, " ")
    end
    return result
end

function dataset.word_ngrams(text, ngram_size)
    assert(type(text) == "string", "evaluation text must be a string")
    ngram_size = exact_integer(ngram_size, "ngram_size", 1)
    return ngrams_from_words(normalized_words(text), ngram_size)
end

local function entry_text(entry, label)
    if type(entry) == "string" then return entry end
    assert(type(entry) == "table" and type(entry.prompt) == "string",
        label .. " must be a string or an item with a string prompt")
    return entry.prompt
end

function dataset.decontaminate(evaluation, corpus, options)
    assert(options == nil or type(options) == "table", "decontamination options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "ngram_size", "unknown decontamination option: " .. tostring(key))
    end
    local ngram_size = exact_integer(options.ngram_size == nil and 8 or options.ngram_size,
        "ngram_size", 1)
    local evaluation_count = dense_array(evaluation, "evaluation", true)
    local corpus_count = dense_array(corpus, "corpus", true)
    local evaluation_lookup = {}
    for index = 1, evaluation_count do
        local text = entry_text(evaluation[index], "evaluation[" .. index .. "]")
        local present = {}
        for _, ngram in ipairs(ngrams_from_words(normalized_words(text), ngram_size)) do
            if not present[ngram] then
                present[ngram] = true
                local entries = evaluation_lookup[ngram]
                if entries == nil then
                    entries = {}
                    evaluation_lookup[ngram] = entries
                end
                entries[#entries + 1] = index
            end
        end
    end
    local matches, seen = {}, {}
    for index = 1, corpus_count do
        local text = entry_text(corpus[index], "corpus[" .. index .. "]")
        for _, ngram in ipairs(ngrams_from_words(normalized_words(text), ngram_size)) do
            local entries = evaluation_lookup[ngram]
            if entries ~= nil then
                for _, evaluation_index in ipairs(entries) do
                    local key = evaluation_index .. ":" .. index
                    if not seen[key] then
                        seen[key] = true
                        matches[#matches + 1] = setmetatable({
                            evaluation_index = evaluation_index,
                            corpus_index = index,
                            ngram = ngram,
                        }, json.object)
                    end
                end
            end
        end
    end
    table.sort(matches, function(a, b)
        if a.evaluation_index ~= b.evaluation_index then
            return a.evaluation_index < b.evaluation_index
        end
        if a.corpus_index ~= b.corpus_index then return a.corpus_index < b.corpus_index end
        return a.ngram < b.ngram
    end)
    local matched_evaluation, matched_corpus = {}, {}
    for _, match in ipairs(matches) do
        matched_evaluation[match.evaluation_index] = true
        matched_corpus[match.corpus_index] = true
    end
    local matched_evaluation_indices, matched_corpus_indices = {}, {}
    for index = 1, evaluation_count do
        if matched_evaluation[index] then matched_evaluation_indices[#matched_evaluation_indices + 1] = index end
    end
    for index = 1, corpus_count do
        if matched_corpus[index] then matched_corpus_indices[#matched_corpus_indices + 1] = index end
    end
    local scope = setmetatable({
        evaluation_items = evaluation_count,
        corpus_items = corpus_count,
        ngram_size = ngram_size,
        normalized_words = true,
    }, json.object)
    local contaminated = #matches > 0
    return setmetatable({
        ngram_size = ngram_size,
        evaluation_count = evaluation_count,
        corpus_count = corpus_count,
        contaminated = contaminated,
        clean = not contaminated,
        match_count = #matches,
        matches = setmetatable(matches, json.array),
        matched_evaluation_indices = setmetatable(matched_evaluation_indices, json.array),
        matched_corpus_indices = setmetatable(matched_corpus_indices, json.array),
        matched_evaluation_count = #matched_evaluation_indices,
        matched_corpus_count = #matched_corpus_indices,
        scope = scope,
    }, json.object)
end

local function check_item(raw, split, formulation, first_choice_count, seen, copied)
    assert(type(raw) == "table", "task item must be a table")
    local counts = {}
    for key in pairs(raw) do
        assert(key == "id" or key == "prompt" or key == "mode" or key == "choices"
            or key == "answer" or key == "target", "unknown task item field: " .. tostring(key))
        counts[key] = true
    end
    assert(type(raw.id) == "string" and raw.id ~= "", "task item id must be a nonempty string")
    assert(type(raw.prompt) == "string" and raw.prompt ~= "", "task item prompt must be a nonempty string")
    local mode = raw.mode == nil and "default" or raw.mode
    assert(type(mode) == "string" and mode ~= "", "task item mode must be a nonempty string")
    assert(mode ~= "all", "task item mode 'all' is reserved for aggregate metrics")
    assert(not seen.ids[raw.id], "task item id must be unique across splits")
    local normalized_prompt = dataset.normalize_text(raw.prompt)
    local prior = seen.prompts[normalized_prompt]
    if prior ~= nil then
        if prior.split == split then
            error(("duplicate task item prompt in split %s: %s"):format(split, prior.id), 0)
        end
        error(("held-out split overlap between %s and %s for prompt id %s")
            :format(prior.split, split, raw.id), 0)
    end
    seen.ids[raw.id] = split
    seen.prompts[normalized_prompt] = { split = split, id = raw.id }
    local item = { id = raw.id, prompt = raw.prompt, mode = mode }
    if formulation == "fg" then
        assert(raw.target ~= nil, "fg task item requires target")
        assert(type(raw.target) == "string" and raw.target ~= "", "fg task item target must be a nonempty string")
        assert(not counts.choices and not counts.answer, "fg task item cannot have choices or answer")
        item.target = raw.target
    else
        assert(raw.choices ~= nil and raw.answer ~= nil,
            formulation .. " task item requires choices and answer")
        assert(not counts.target, formulation .. " task item cannot have target")
        local count = dense_array(raw.choices, "task item choices")
        assert(count >= 2, "task item choices must contain at least two entries")
        local choices = {}
        for index = 1, count do
            local choice = raw.choices[index]
            assert(type(choice) == "string" and choice ~= "", "task item choices must be nonempty strings")
            choices[index] = choice
        end
        local answer = exact_integer(raw.answer, "task item answer", 1)
        assert(answer <= count, "task item answer is outside the choice range")
        if first_choice_count ~= nil then
            assert(count == first_choice_count, "task choices count must be consistent across items")
        end
        item.choices = setmetatable(choices, json.array)
        item.answer = answer
    end
    copied[#copied + 1] = setmetatable(item, json.object)
    return item.choices and #item.choices or nil
end

function dataset.task(spec, options)
    assert(type(spec) == "table", "eval task specification must be a table")
    for key in pairs(spec) do
        assert(key == "name" or key == "formulation" or key == "model_phase" or key == "long_context"
            or key == "splits" or key == "exact_match_lowercase", "unknown eval task field: " .. tostring(key))
    end
    assert(options == nil or type(options) == "table", "eval task options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "decontamination_ngram_size" or key == "reject_contamination"
            or key == "decontamination_corpus", "unknown eval task option: " .. tostring(key))
    end
    local ngram_size = exact_integer(options.decontamination_ngram_size == nil and 8
        or options.decontamination_ngram_size, "decontamination_ngram_size", 1)
    local reject_contamination = options.reject_contamination
    if reject_contamination == nil then reject_contamination = true end
    assert(type(reject_contamination) == "boolean", "reject_contamination must be a boolean")
    local external_corpus = options.decontamination_corpus
    if external_corpus ~= nil then dense_array(external_corpus, "decontamination_corpus", true) end

    assert(type(spec.name) == "string" and spec.name ~= "", "eval task name must be a nonempty string")
    assert(formulations[spec.formulation], "eval task formulation must be cf, mcf, probability, or fg")
    assert(phases[spec.model_phase], "eval task model_phase must be base or post_training")
    local long_context = spec.long_context == nil and "none" or spec.long_context
    assert(context_kinds[long_context],
        "eval task long_context must be none, ruler_style, or after_sft")
    if long_context == "ruler_style" then
        assert(spec.model_phase == "base",
            "ruler_style long-context evaluation requires model_phase = base")
    elseif long_context == "after_sft" then
        assert(spec.model_phase == "post_training",
            "after_sft long-context evaluation requires model_phase = post_training")
    end
    local lowercase = spec.exact_match_lowercase
    if lowercase == nil then lowercase = false end
    assert(type(lowercase) == "boolean", "eval task exact_match_lowercase must be a boolean")
    assert(type(spec.splits) == "table", "eval task splits must be a table")
    for key in pairs(spec.splits) do
        assert(split_names[key], "unknown eval task split: " .. tostring(key))
    end

    local splits, split_counts, seen = {}, {}, { ids = {}, prompts = {} }
    local first_choice_count
    local provided = 0
    for _, split in ipairs(split_order) do
        local raw_items = spec.splits[split]
        if raw_items ~= nil then
            local count = dense_array(raw_items, "eval task split " .. split)
            local copied = {}
            for index = 1, count do
                local choices = check_item(raw_items[index], split, spec.formulation, first_choice_count, seen, copied)
                if choices ~= nil and first_choice_count == nil then first_choice_count = choices end
            end
            splits[split] = setmetatable(copied, json.array)
            split_counts[split] = count
            provided = provided + 1
        end
    end
    assert(provided > 0, "eval task requires at least one split")
    assert(splits.validation ~= nil or splits.test ~= nil,
        "eval task requires a validation or test split")

    local corpus_items = {}
    for _, item in ipairs(splits.train or {}) do corpus_items[#corpus_items + 1] = item end
    for _, entry in ipairs(external_corpus or {}) do corpus_items[#corpus_items + 1] = entry end
    local checks = {}
    for _, split in ipairs({ "validation", "test" }) do
        if splits[split] ~= nil then
            local report = dataset.decontaminate(splits[split], corpus_items, { ngram_size = ngram_size })
            checks[#checks + 1] = setmetatable({
                split = split,
                clean = report.clean,
                match_count = report.match_count,
                matches = report.matches,
                matched_evaluation_indices = report.matched_evaluation_indices,
                matched_corpus_indices = report.matched_corpus_indices,
                scope = report.scope,
            }, json.object)
            if not report.clean and reject_contamination then
                local match = report.matches[1]
                local eval_item = splits[split][match.evaluation_index]
                local corpus_label
                if match.corpus_index <= #(splits.train or {}) then
                    corpus_label = "train item " .. splits.train[match.corpus_index].id
                else
                    corpus_label = "external corpus item "
                        .. tostring(match.corpus_index - #(splits.train or {}))
                end
                error(("contaminated evaluation prompt: split=%s item=%s shares '%s' with %s")
                    :format(split, eval_item.id, match.ngram, corpus_label), 0)
            end
        end
    end

    return setmetatable({
        name = spec.name,
        formulation = spec.formulation,
        model_phase = spec.model_phase,
        long_context = long_context,
        exact_match_lowercase = lowercase,
        split_counts = setmetatable(split_counts, json.object),
        splits = setmetatable(splits, json.object),
        contamination_checks = setmetatable(checks, json.array),
    }, json.object)
end

return dataset
