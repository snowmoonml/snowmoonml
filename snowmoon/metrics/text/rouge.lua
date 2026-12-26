-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")
local bleu = require("snowmoon.metrics.text.bleu")
local porter = require("snowmoon.metrics.text.porter")

local check_dense_array = bleu.check_dense_array
local check_segment_references = bleu.check_segment_references

local rouge_methods = {}

local function rouge_order(name)
    if name == "rougeL" or name == "rougeLsum" then return true end
    local order = name:match("^rouge([1-9])$")
    return order ~= nil and tonumber(order) or nil
end

local function new_rouge(options)
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "rouge_types" or name == "use_stemmer" or name == "split_summaries",
            "unknown metric option: " .. tostring(name))
    end
    local types = options.rouge_types
    if types == nil then types = { "rouge1", "rouge2", "rougeL", "rougeLsum" } end
    local length = check_dense_array(types, "rouge rouge_types")
    assert(length > 0, "rouge rouge_types must not be empty")
    local selected, seen = {}, {}
    for index = 1, length do
        local name = types[index]
        assert(type(name) == "string" and rouge_order(name),
            "rouge rouge_types entries must be rouge1..rouge9, rougeL, or rougeLsum")
        assert(not seen[name], "rouge rouge_types contains duplicate: " .. name)
        seen[name] = true
        selected[#selected + 1] = name
    end
    local use_stemmer = options.use_stemmer
    if use_stemmer == nil then use_stemmer = false end
    assert(type(use_stemmer) == "boolean", "rouge use_stemmer must be a boolean")
    local split_summaries = options.split_summaries
    if split_summaries == nil then split_summaries = false end
    assert(type(split_summaries) == "boolean", "rouge split_summaries must be a boolean")
    local sums = {}
    for _, name in ipairs(selected) do
        sums[name] = { precision = 0, recall = 0, fmeasure = 0 }
    end
    return setmetatable({ _types = selected, _sums = sums, _count = 0, _use_stemmer = use_stemmer,
        _split_summaries = split_summaries, _segments = {} }, { __index = rouge_methods })
end

local function rouge_tokens(segment, use_stemmer)
    local text = segment:lower()
    text = text:gsub("[^a-z0-9]+", " ")
    local tokens = {}
    for token in text:gmatch("%S+") do
        if use_stemmer and #token > 3 then token = porter.stem(token) end
        tokens[#tokens + 1] = token
    end
    return tokens
end

local function rouge_fmeasure(precision, recall)
    if precision + recall == 0 then return 0 end
    return 2 * precision * recall / (precision + recall)
end

local function rouge_ngram_counts(tokens, order)
    local counts = {}
    local total = 0
    for start = 1, #tokens - order + 1 do
        local parts = {}
        for offset = 0, order - 1 do
            local token = tokens[start + offset]
            parts[offset + 1] = #token .. ":" .. token
        end
        local key = table.concat(parts, "|")
        counts[key] = (counts[key] or 0) + 1
        total = total + 1
    end
    return counts, total
end

local function rouge_score_ngrams(reference, prediction, order)
    local ref_ngrams, ref_total = rouge_ngram_counts(reference, order)
    local pred_ngrams, pred_total = rouge_ngram_counts(prediction, order)
    local intersection = 0
    for key, count in pairs(ref_ngrams) do
        local other = pred_ngrams[key]
        if other ~= nil then intersection = intersection + math.min(count, other) end
    end
    local precision = intersection / math.max(pred_total, 1)
    local recall = intersection / math.max(ref_total, 1)
    return { precision = precision, recall = recall, fmeasure = rouge_fmeasure(precision, recall) }
end

local function rouge_lcs_table(reference, prediction)
    local rows, columns = #reference, #prediction
    local table_ = {}
    for i = 0, rows do
        table_[i] = {}
        for j = 0, columns do table_[i][j] = 0 end
    end
    for i = 1, rows do
        for j = 1, columns do
            if reference[i] == prediction[j] then
                table_[i][j] = table_[i - 1][j - 1] + 1
            else
                local up, left = table_[i - 1][j], table_[i][j - 1]
                table_[i][j] = up > left and up or left
            end
        end
    end
    return table_
end

local function rouge_backtrack(table_, reference, prediction)
    local i, j = #reference, #prediction
    local indices = {}
    while i > 0 and j > 0 do
        if reference[i] == prediction[j] then
            indices[#indices + 1] = i
            i, j = i - 1, j - 1
        elseif table_[i][j - 1] > table_[i - 1][j] then
            j = j - 1
        else
            i = i - 1
        end
    end
    local reversed = {}
    for index = #indices, 1, -1 do reversed[#reversed + 1] = indices[index] end
    return reversed
end

local function rouge_score_lcs(reference, prediction)
    if #reference == 0 or #prediction == 0 then
        return { precision = 0, recall = 0, fmeasure = 0 }
    end
    local table_ = rouge_lcs_table(reference, prediction)
    local length = table_[#reference][#prediction]
    local precision = length / #prediction
    local recall = length / #reference
    return { precision = precision, recall = recall, fmeasure = rouge_fmeasure(precision, recall) }
end

local abbreviations = {}
for _, word in ipairs({ "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "inc", "ltd",
    "co", "corp", "dept", "fig", "no", "vol", "p", "pp", "ed", "eds", "approx", "est", "e.g", "i.e",
    "u.s", "a.m", "p.m", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov",
    "dec", "mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun" }) do
    abbreviations[word] = true
end

local function rouge_split_sentences(text, split_summaries)
    if not split_summaries then
        local sentences = {}
        for line in (text .. "\n"):gmatch("([^\n]*)\n") do
            if line ~= "" then sentences[#sentences + 1] = line end
        end
        return sentences
    end
    local sentences, buffer = {}, {}
    local length = #text
    local index = 1
    local function flush()
        local sentence = table.concat(buffer):gsub("^%s+", ""):gsub("%s+$", ""):gsub("%s+", " ")
        if sentence ~= "" then sentences[#sentences + 1] = sentence end
        buffer = {}
    end
    while index <= length do
        local char = text:sub(index, index)
        if char == "." or char == "!" or char == "?" then
            local stop = index
            while stop <= length and text:sub(stop, stop):match("[%.%!%?]") do stop = stop + 1 end
            local term = text:sub(index, stop - 1)
            local after = stop
            while after <= length and text:sub(after, after):match("[\"'%)%]}%%]") do after = after + 1 end
            local whitespace = after > length or text:sub(after, after):match("%s") ~= nil
            local boundary = whitespace
            if boundary then
                if term:match("^%.%.%.$") then
                    local next_char = text:sub(after):match("%S")
                    if next_char ~= nil and next_char:match("%l") then boundary = false end
                elseif term == "." then
                    local before = table.concat(buffer)
                    local token = before:match("([%a%d%.]+)$") or ""
                    local lower = token:lower():gsub("%.$", "")
                    if abbreviations[lower] then boundary = false end
                end
            end
            if boundary then
                buffer[#buffer + 1] = text:sub(index, after - 1)
                flush()
                index = after
                while index <= length and text:sub(index, index):match("%s") do index = index + 1 end
            else
                buffer[#buffer + 1] = text:sub(index, stop - 1)
                index = stop
                while index < after do
                    buffer[#buffer + 1] = text:sub(index, index)
                    index = index + 1
                end
            end
        else
            buffer[#buffer + 1] = char
            index = index + 1
        end
    end
    flush()
    return sentences
end

local function rouge_score_lcs_sum(reference_text, prediction_text, use_stemmer, split_summaries)
    local ref_sentences, pred_sentences = {}, {}
    for _, line in ipairs(rouge_split_sentences(reference_text, split_summaries)) do
        ref_sentences[#ref_sentences + 1] = rouge_tokens(line, use_stemmer)
    end
    for _, line in ipairs(rouge_split_sentences(prediction_text, split_summaries)) do
        pred_sentences[#pred_sentences + 1] = rouge_tokens(line, use_stemmer)
    end
    if #ref_sentences == 0 or #pred_sentences == 0 then
        return { precision = 0, recall = 0, fmeasure = 0 }
    end
    local ref_total, pred_total = 0, 0
    local ref_counts, pred_counts = {}, {}
    for _, sentence in ipairs(ref_sentences) do
        ref_total = ref_total + #sentence
        for _, token in ipairs(sentence) do ref_counts[token] = (ref_counts[token] or 0) + 1 end
    end
    for _, sentence in ipairs(pred_sentences) do
        pred_total = pred_total + #sentence
        for _, token in ipairs(sentence) do pred_counts[token] = (pred_counts[token] or 0) + 1 end
    end
    if ref_total == 0 or pred_total == 0 then
        return { precision = 0, recall = 0, fmeasure = 0 }
    end
    local hits = 0
    for _, ref_sentence in ipairs(ref_sentences) do
        local union = {}
        for _, pred_sentence in ipairs(pred_sentences) do
            local table_ = rouge_lcs_table(ref_sentence, pred_sentence)
            for _, index in ipairs(rouge_backtrack(table_, ref_sentence, pred_sentence)) do
                union[index] = true
            end
        end
        local indices = {}
        for index in pairs(union) do indices[#indices + 1] = index end
        table.sort(indices)
        for _, index in ipairs(indices) do
            local token = ref_sentence[index]
            if (pred_counts[token] or 0) > 0 then
                hits = hits + 1
                pred_counts[token] = pred_counts[token] - 1
                if (ref_counts[token] or 0) > 0 then
                    ref_counts[token] = ref_counts[token] - 1
                end
            end
        end
    end
    local precision = hits / pred_total
    local recall = hits / ref_total
    return { precision = precision, recall = recall, fmeasure = rouge_fmeasure(precision, recall) }
end

local function rouge_scores(reference_text, prediction_text, types, use_stemmer, split_summaries)
    local result = {}
    local ref_tokens, pred_tokens = rouge_tokens(reference_text, use_stemmer), rouge_tokens(prediction_text, use_stemmer)
    for _, name in ipairs(types) do
        if name == "rougeL" then
            result[name] = rouge_score_lcs(ref_tokens, pred_tokens)
        elseif name == "rougeLsum" then
            result[name] = rouge_score_lcs_sum(reference_text, prediction_text, use_stemmer, split_summaries)
        else
            result[name] = rouge_score_ngrams(ref_tokens, pred_tokens, rouge_order(name))
        end
    end
    return result
end

function rouge_methods:update(references, predictions)
    capture.require_eager("updating a metric")
    replay.reject("updating a metric")
    local prediction_count = check_dense_array(predictions, "rouge predictions")
    assert(prediction_count > 0, "rouge update expects at least one prediction")
    local reference_count = check_dense_array(references, "rouge references")
    assert(reference_count == prediction_count, "rouge references length must match predictions")
    local additions = {}
    for _, name in ipairs(self._types) do additions[name] = { precision = 0, recall = 0, fmeasure = 0 } end
    local segment_scores = {}
    for segment = 1, prediction_count do
        local prediction = predictions[segment]
        assert(type(prediction) == "string", "rouge predictions must be strings")
        local targets = check_segment_references(references[segment], segment, "rouge")
        local best = nil
        for _, target in ipairs(targets) do
            local scores = rouge_scores(target, prediction, self._types, self._use_stemmer, self._split_summaries)
            if best == nil then
                best = scores
            else
                for _, name in ipairs(self._types) do
                    if scores[name].fmeasure > best[name].fmeasure then best[name] = scores[name] end
                end
            end
        end
        segment_scores[segment] = {}
        for _, name in ipairs(self._types) do
            additions[name].precision = additions[name].precision + best[name].precision
            additions[name].recall = additions[name].recall + best[name].recall
            additions[name].fmeasure = additions[name].fmeasure + best[name].fmeasure
            segment_scores[segment][name] = { precision = best[name].precision, recall = best[name].recall,
                fmeasure = best[name].fmeasure }
        end
    end
    for _, name in ipairs(self._types) do
        local sum = self._sums[name]
        sum.precision = sum.precision + additions[name].precision
        sum.recall = sum.recall + additions[name].recall
        sum.fmeasure = sum.fmeasure + additions[name].fmeasure
    end
    for segment = 1, prediction_count do
        self._segments[#self._segments + 1] = segment_scores[segment]
    end
    self._count = self._count + prediction_count
    return self
end

function rouge_methods:compute()
    local result = {}
    for _, name in ipairs(self._types) do
        local sum = self._sums[name]
        if self._count == 0 then
            result[name] = { precision = 0, recall = 0, fmeasure = 0 }
        else
            result[name] = { precision = sum.precision / self._count, recall = sum.recall / self._count,
                fmeasure = sum.fmeasure / self._count }
        end
    end
    return result
end

local function bootstrap_percentile(sorted, q)
    local count = #sorted
    if count == 0 then return 0 end
    if count == 1 then return sorted[1] end
    local position = q * (count - 1)
    local low = math.floor(position) + 1
    local high = math.min(count, low + 1)
    local fraction = position - (low - 1)
    return sorted[low] * (1 - fraction) + sorted[high] * fraction
end

function rouge_methods:bootstrap_ci(options)
    capture.require_eager("computing ROUGE confidence intervals")
    replay.reject("computing ROUGE confidence intervals")
    assert(options == nil or type(options) == "table", "rouge bootstrap_ci options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "n_samples" or key == "confidence_interval" or key == "seed",
            "unknown rouge bootstrap_ci option: " .. tostring(key))
    end
    local n_samples = options.n_samples == nil and 1000 or options.n_samples
    assert(type(n_samples) == "number" and n_samples >= 1 and n_samples < 2^53 and n_samples % 1 == 0,
        "rouge bootstrap_ci n_samples must be a positive exact integer")
    local confidence = options.confidence_interval == nil and 0.95 or options.confidence_interval
    assert(type(confidence) == "number" and confidence == confidence and confidence >= 0 and confidence <= 1,
        "rouge bootstrap_ci confidence_interval must be in [0, 1]")
    local seed = options.seed == nil and 1 or options.seed
    assert(type(seed) == "number" and seed >= 0 and seed <= 4294967295 and seed % 1 == 0,
        "rouge bootstrap_ci seed must be an unsigned 32-bit integer")
    local result = {}
    local count = #self._segments
    local tail = (1 - confidence) / 2
    local modulus = 2147483647
    local measures = { "precision", "recall", "fmeasure" }
    for _, name in ipairs(self._types) do
        local entry = { low = {}, mid = {}, high = {} }
        if count == 0 then
            for _, measure in ipairs(measures) do
                entry.low[measure], entry.mid[measure], entry.high[measure] = 0, 0, 0
            end
        else
            local samples = { precision = {}, recall = {}, fmeasure = {} }
            local state = (seed % (modulus - 1)) + 1
            for sample = 1, n_samples do
                local totals = { precision = 0, recall = 0, fmeasure = 0 }
                for _ = 1, count do
                    state = (state * 48271) % modulus
                    local pick = ((state - 1) % count) + 1
                    local score = self._segments[pick][name]
                    for _, measure in ipairs(measures) do
                        totals[measure] = totals[measure] + score[measure]
                    end
                end
                for _, measure in ipairs(measures) do
                    samples[measure][sample] = totals[measure] / count
                end
            end
            for _, measure in ipairs(measures) do
                local sorted = {}
                for index = 1, n_samples do sorted[index] = samples[measure][index] end
                table.sort(sorted)
                entry.low[measure] = bootstrap_percentile(sorted, tail)
                entry.mid[measure] = bootstrap_percentile(sorted, 0.5)
                entry.high[measure] = bootstrap_percentile(sorted, 1 - tail)
            end
        end
        result[name] = entry
    end
    return result
end

function rouge_methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    for _, name in ipairs(self._types) do
        self._sums[name] = { precision = 0, recall = 0, fmeasure = 0 }
    end
    self._count = 0
    self._segments = {}
    return self
end

return { rouge = new_rouge }
