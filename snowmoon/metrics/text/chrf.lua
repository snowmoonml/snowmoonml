-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")
local bleu = require("snowmoon.metrics.text.bleu")

local check_dense_array = bleu.check_dense_array
local check_segment_references = bleu.check_segment_references

local chrf_methods = {}

local punctuation = {}
for character in ("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"):gmatch(".") do punctuation[character] = true end

local function boolean_option(options, name)
    local value = options[name]
    if value == nil then return false end
    assert(type(value) == "boolean", "chrf " .. name .. " must be a boolean")
    return value
end

local function new_chrf(options)
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "char_order" or name == "word_order" or name == "beta" or name == "lowercase"
            or name == "whitespace" or name == "eps_smoothing", "unknown metric option: " .. tostring(name))
    end
    local char_order = options.char_order == nil and 6 or options.char_order
    assert(type(char_order) == "number" and char_order >= 1 and char_order < 2^53 and char_order % 1 == 0,
        "chrf char_order must be a positive exact integer")
    local word_order = options.word_order == nil and 0 or options.word_order
    assert(type(word_order) == "number" and word_order >= 0 and word_order < 2^53 and word_order % 1 == 0,
        "chrf word_order must be a non-negative exact integer")
    local beta = options.beta == nil and 2 or options.beta
    assert(type(beta) == "number" and beta > 0 and beta < math.huge,
        "chrf beta must be positive and finite")
    local stats = {}
    for index = 1, 3 * (char_order + word_order) do stats[index] = 0 end
    return setmetatable({
        _char_order = char_order, _word_order = word_order, _order = char_order + word_order,
        _factor = beta * beta, _beta = beta,
        _lowercase = boolean_option(options, "lowercase"),
        _whitespace = boolean_option(options, "whitespace"),
        _eps_smoothing = boolean_option(options, "eps_smoothing"),
        _stats = stats, _segments = 0,
    }, { __index = chrf_methods })
end

local function utf8_characters(text)
    local result, index = {}, 1
    while index <= #text do
        local byte = text:byte(index)
        local length = 1
        if byte >= 0xC2 and byte <= 0xDF then length = 2
        elseif byte >= 0xE0 and byte <= 0xEF then length = 3
        elseif byte >= 0xF0 and byte <= 0xF4 then length = 4 end
        if index + length - 1 > #text then length = 1 end
        result[#result + 1] = text:sub(index, index + length - 1)
        index = index + length
    end
    return result
end

local function extract_char_ngrams(text, order, whitespace)
    if not whitespace then text = text:gsub("%s+", "") end
    local characters = utf8_characters(text)
    local counters = {}
    for n = 1, order do
        local counts, total = {}, 0
        for start = 1, #characters - n + 1 do
            local key = table.concat(characters, "", start, start + n - 1)
            counts[key] = (counts[key] or 0) + 1
            total = total + 1
        end
        counters[n] = { counts = counts, total = total }
    end
    return counters
end

local function punctuation_tokens(sentence)
    local tokens = {}
    for word in sentence:gmatch("%S+") do
        if #word == 1 then
            tokens[#tokens + 1] = word
        else
            local last, first = word:sub(-1), word:sub(1, 1)
            if punctuation[last] then
                tokens[#tokens + 1] = word:sub(1, -2)
                tokens[#tokens + 1] = last
            elseif punctuation[first] then
                tokens[#tokens + 1] = first
                tokens[#tokens + 1] = word:sub(2)
            else
                tokens[#tokens + 1] = word
            end
        end
    end
    return tokens
end

local function extract_word_ngrams(tokens, n)
    local counts, total = {}, 0
    for start = 1, #tokens - n + 1 do
        local parts = {}
        for offset = 0, n - 1 do parts[offset + 1] = tokens[start + offset] end
        local key = table.concat(parts, " ")
        counts[key] = (counts[key] or 0) + 1
        total = total + 1
    end
    return { counts = counts, total = total }
end

local function segment_ngrams(text, config)
    local counters = extract_char_ngrams(text, config._char_order, config._whitespace)
    if config._word_order > 0 then
        local words = punctuation_tokens(text)
        for n = 1, config._word_order do
            counters[#counters + 1] = extract_word_ngrams(words, n)
        end
    end
    return counters
end

local function match_statistics(hypothesis, reference)
    local hyp_count = reference.total > 0 and hypothesis.total or 0
    local match_count = 0
    for key, count in pairs(hypothesis.counts) do
        local ref_count = reference.counts[key]
        if ref_count ~= nil then match_count = match_count + math.min(count, ref_count) end
    end
    return hyp_count, reference.total, match_count
end

local function f_score(stats, order, factor, eps_smoothing)
    local eps = 1e-16
    if eps_smoothing then
        local total = 0
        for index = 0, order - 1 do
            local n_hyp, n_ref, n_match = stats[3 * index + 1], stats[3 * index + 2], stats[3 * index + 3]
            local precision = n_hyp > 0 and n_match / n_hyp or eps
            local recall = n_ref > 0 and n_match / n_ref or eps
            local denominator = factor * precision + recall
            total = total + (denominator > 0 and ((1 + factor) * precision * recall / denominator) or eps)
        end
        return 100 * total / order
    end
    local average_precision, average_recall, effective_order = 0, 0, 0
    for index = 0, order - 1 do
        local n_hyp, n_ref, n_match = stats[3 * index + 1], stats[3 * index + 2], stats[3 * index + 3]
        if n_hyp > 0 and n_ref > 0 then
            average_precision = average_precision + n_match / n_hyp
            average_recall = average_recall + n_match / n_ref
            effective_order = effective_order + 1
        end
    end
    if effective_order == 0 then return 0 end
    average_precision, average_recall = average_precision / effective_order, average_recall / effective_order
    if average_precision + average_recall == 0 then return 0 end
    return 100 * ((1 + factor) * average_precision * average_recall)
        / (factor * average_precision + average_recall)
end

local function preprocess(segment, lowercase)
    return lowercase and segment:lower() or segment
end

function chrf_methods:update(hypotheses, references)
    capture.require_eager("updating a metric")
    replay.reject("updating a metric")
    local hypothesis_count = check_dense_array(hypotheses, "chrf hypotheses")
    assert(hypothesis_count > 0, "chrf update expects at least one hypothesis")
    local reference_count = check_dense_array(references, "chrf references")
    assert(reference_count == hypothesis_count, "chrf references length must match hypotheses")
    local additions = {}
    for index = 1, #self._stats do additions[index] = 0 end
    for segment = 1, hypothesis_count do
        local hypothesis = hypotheses[segment]
        assert(type(hypothesis) == "string", "chrf hypotheses must be strings")
        local refs = check_segment_references(references[segment], segment, "chrf")
        local hypothesis_ngrams = segment_ngrams(preprocess(hypothesis, self._lowercase), self)
        local best_stats, best_score = nil, -1.0
        for ref_index = 1, #refs do
            local reference_ngrams = segment_ngrams(preprocess(refs[ref_index], self._lowercase), self)
            local stats = {}
            for order_index = 1, self._order do
                local n_hyp, n_ref, n_match = match_statistics(hypothesis_ngrams[order_index],
                    reference_ngrams[order_index])
                stats[3 * order_index - 2], stats[3 * order_index - 1], stats[3 * order_index] =
                    n_hyp, n_ref, n_match
            end
            local score = f_score(stats, self._order, self._factor, self._eps_smoothing)
            if score > best_score then
                best_stats, best_score = stats, score
            end
        end
        for index = 1, #best_stats do additions[index] = additions[index] + best_stats[index] end
    end
    for index = 1, #additions do
        local total = self._stats[index] + additions[index]
        assert(total < 2^53, "chrf count exceeds Lua's exact integer range")
        self._stats[index] = total
    end
    self._segments = self._segments + hypothesis_count
    return self
end

function chrf_methods:compute()
    if self._segments == 0 then return 0 end
    return f_score(self._stats, self._order, self._factor, self._eps_smoothing)
end

function chrf_methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    for index = 1, #self._stats do self._stats[index] = 0 end
    self._segments = 0
    return self
end

return { chrf = new_chrf }
