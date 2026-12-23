-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local common = require("snowmoon.metrics.common")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local text = {}
local perplexity_methods = {}
local bleu_methods = {}

local function validate_update(options)
    capture.require_eager("updating a metric")
    replay.reject("updating a metric")
    assert(options == nil or type(options) == "table", "expected metric update options table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "mask", "unknown metric update option: " .. tostring(name))
    end
    return options
end

-- Perplexity -----------------------------------------------------------------

local function new_perplexity(options)
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "axis" or name == "ignore_index", "unknown metric option: " .. tostring(name))
    end
    local axis = options.axis
    if axis ~= nil then axis = common.positive_integer(axis, "axis") end
    local ignore = options.ignore_index
    if ignore ~= nil then ignore = common.integer(ignore, "ignore_index") end
    return setmetatable({ _axis = axis, _ignore = ignore, _nll_sum = 0, _count = 0 },
        { __index = perplexity_methods })
end

function perplexity_methods:update(predictions, targets, options)
    options = validate_update(options)
    local target_state = tensor.state(targets)
    assert(target_state and dtype.is_integer(target_state.buffer.dtype),
        "perplexity expects floating-point logits and integer targets")
    local device = common.validate_metric_device(target_state.buffer.device)
    local input_state = tensor.state(predictions)
    assert(input_state ~= nil and dtype.is_floating(input_state.buffer.dtype),
        "perplexity expects floating-point logits and integer targets")
    assert(input_state.buffer.device == device, "metric tensors must share a device")
    local input_rank = #input_state.shape
    assert(input_rank == #target_state.shape + 1,
        "perplexity logits must have one additional class axis")
    local axis = layout.index(self._axis or input_rank, input_rank, "metric class axis")
    local outer, permutation = {}, {}
    for dimension = 1, input_rank do
        if dimension ~= axis then
            outer[#outer + 1], permutation[#permutation + 1] = input_state.shape[dimension], dimension
        end
    end
    assert(layout.same_shape(outer, target_state.shape),
        "perplexity target shape must match logits without the class axis")
    permutation[#permutation + 1] = axis
    local classes = input_state.shape[axis]
    assert(classes >= 1, "perplexity requires at least one class")
    local raw = predictions:permute(permutation):contiguous():to_table({ flat = true })
    local labels = common.target_labels(targets, device)
    local mask = common.mask_flags(options.mask, target_state, device)
    local active = common.active_indices(labels, mask, self._ignore)
    local nll_sum, count = 0, 0
    for _, index in ipairs(active) do
        local label = labels[index]
        assert(label >= 1 and label <= classes and label % 1 == 0,
            "perplexity target ID is outside the class range")
        local offset = (index - 1) * classes
        local maximum = -math.huge
        for class = 1, classes do
            local value = tonumber(raw[offset + class])
            assert(value == value and math.abs(value) < math.huge,
                "perplexity logits must be finite")
            if value > maximum then maximum = value end
        end
        local total = 0
        for class = 1, classes do
            total = total + math.exp(tonumber(raw[offset + class]) - maximum)
        end
        local nll = maximum + math.log(total) - tonumber(raw[offset + label])
        nll_sum = nll_sum + nll
        count = count + 1
        assert(nll_sum == nll_sum and math.abs(nll_sum) < math.huge,
            "perplexity accumulated negative log-likelihood overflowed")
    end
    self._nll_sum = self._nll_sum + nll_sum
    self._count = self._count + count
    assert(self._count < 2^53, "metric count exceeds Lua's exact integer range")
    return self
end

function perplexity_methods:compute()
    if self._count == 0 then return 0 end
    return math.exp(self._nll_sum / self._count)
end

function perplexity_methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    self._nll_sum, self._count = 0, 0
    return self
end

-- BLEU -----------------------------------------------------------------------

local smooth_defaults = { floor = 0.1, ["add-k"] = 1 }
local smooth_allowed = { none = true, floor = true, ["add-k"] = true, exp = true }

local function new_bleu(options)
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "max_ngram_order" or name == "smooth_method" or name == "smooth_value"
            or name == "effective_order" or name == "lowercase" or name == "tokenizer",
            "unknown metric option: " .. tostring(name))
    end
    local order = options.max_ngram_order == nil and 4 or options.max_ngram_order
    assert(type(order) == "number" and order >= 1 and order < 2^53 and order % 1 == 0,
        "bleu max_ngram_order must be a positive exact integer")
    local method = options.smooth_method == nil and "exp" or options.smooth_method
    assert(type(method) == "string" and smooth_allowed[method],
        "bleu smooth_method must be none, floor, add-k, or exp")
    local value = options.smooth_value
    if value == nil then value = smooth_defaults[method] end
    if method == "floor" or method == "add-k" then
        assert(type(value) == "number" and value == value and value >= 0 and math.abs(value) < math.huge,
            "bleu smooth_value must be a finite non-negative number")
    else
        value = 0
    end
    local effective = options.effective_order
    if effective == nil then effective = false end
    assert(type(effective) == "boolean", "bleu effective_order must be a boolean")
    local lowercase = options.lowercase
    if lowercase == nil then lowercase = false end
    assert(type(lowercase) == "boolean", "bleu lowercase must be a boolean")
    local tokenizer = options.tokenizer == nil and "none" or options.tokenizer
    assert(tokenizer == "none", "bleu tokenizer must be 'none' (whitespace tokenization)")
    local counts, totals = {}, {}
    for index = 1, order do counts[index], totals[index] = 0, 0 end
    return setmetatable({
        _order = order, _smooth_method = method, _smooth_value = value,
        _effective_order = effective, _lowercase = lowercase, _tokenizer = tokenizer,
        _counts = counts, _totals = totals, _sys_len = 0, _ref_len = 0,
    }, { __index = bleu_methods })
end

local function check_dense_array(value, label)
    assert(type(value) == "table", label .. " must be a dense array")
    local length = #value
    for key in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key <= length and key % 1 == 0,
            label .. " must be a dense array")
    end
    return length
end

local function check_segment_references(value, index, prefix)
    prefix = prefix or "bleu"
    if type(value) == "string" then return { value } end
    assert(type(value) == "table", prefix .. " reference entry must be a string or a dense array of strings")
    local length = check_dense_array(value, prefix .. " reference entry " .. index)
    assert(length > 0, prefix .. " reference entry must contain at least one reference")
    local copy = {}
    for ref_index = 1, length do
        local reference = value[ref_index]
        assert(type(reference) == "string", prefix .. " reference entries must be strings")
        copy[ref_index] = reference
    end
    return copy
end

local function tokens_of(segment, lowercase)
    if lowercase then segment = segment:lower() end
    local tokens = {}
    for token in segment:gmatch("%S+") do tokens[#tokens + 1] = token end
    return tokens
end

local function add_ngrams(map, tokens, order, start_index, step)
    for n = 1, order do
        for start = 1, #tokens - n + 1 do
            local parts = {}
            for offset = 0, n - 1 do
                local token = tokens[start + offset]
                parts[offset + 1] = #token .. ":" .. token
            end
            local key = table.concat(parts, "|")
            local entry = map[key]
            if entry == nil then
                map[key] = { count = 0, order = n }
                entry = map[key]
            end
            entry.count = entry.count + step
        end
    end
end

local function merge_reference_map(target, source)
    for key, entry in pairs(source) do
        local current = target[key]
        if current == nil then
            target[key] = { count = entry.count, order = entry.order }
        elseif entry.count > current.count then
            current.count = entry.count
        end
    end
end

local function closest_reference_length(hypothesis_length, reference_lengths)
    local closest_difference, closest_length = nil, nil
    for _, length in ipairs(reference_lengths) do
        local difference = math.abs(hypothesis_length - length)
        if closest_difference == nil or difference < closest_difference
            or (difference == closest_difference and length < closest_length) then
            closest_difference, closest_length = difference, length
        end
    end
    return closest_length
end

function bleu_methods:update(hypotheses, references)
    capture.require_eager("updating a metric")
    replay.reject("updating a metric")
    local hypothesis_count = check_dense_array(hypotheses, "bleu hypotheses")
    assert(hypothesis_count > 0, "bleu update expects at least one hypothesis")
    local reference_count = check_dense_array(references, "bleu references")
    assert(reference_count == hypothesis_count, "bleu references length must match hypotheses")
    local order = self._order
    local count_increments, total_increments = {}, {}
    for index = 1, order do count_increments[index], total_increments[index] = 0, 0 end
    local sys_increment, ref_increment = 0, 0
    for segment = 1, hypothesis_count do
        local hypothesis = hypotheses[segment]
        assert(type(hypothesis) == "string", "bleu hypotheses must be strings")
        local refs = check_segment_references(references[segment], segment, "bleu")
        local hyp_tokens = tokens_of(hypothesis, self._lowercase)
        local hyp_ngrams = {}
        add_ngrams(hyp_ngrams, hyp_tokens, order, 1, 1)
        local ref_ngrams, ref_lengths = {}, {}
        for ref_index = 1, #refs do
            local ref_tokens = tokens_of(refs[ref_index], self._lowercase)
            ref_lengths[ref_index] = #ref_tokens
            local current = {}
            for n = 1, order do
                for start = 1, #ref_tokens - n + 1 do
                    local parts = {}
                    for offset = 0, n - 1 do
                        local token = ref_tokens[start + offset]
                        parts[offset + 1] = #token .. ":" .. token
                    end
                    local key = table.concat(parts, "|")
                    local entry = current[key]
                    if entry == nil then
                        current[key] = { count = 1, order = n }
                    else
                        entry.count = entry.count + 1
                    end
                end
            end
            merge_reference_map(ref_ngrams, current)
        end
        for _, entry in pairs(hyp_ngrams) do
            local n = entry.order
            total_increments[n] = total_increments[n] + entry.count
            local reference = ref_ngrams[_]
            if reference ~= nil then
                count_increments[n] = count_increments[n] + math.min(entry.count, reference.count)
            end
        end
        sys_increment = sys_increment + #hyp_tokens
        ref_increment = ref_increment + closest_reference_length(#hyp_tokens, ref_lengths)
    end
    for index = 1, order do
        self._counts[index] = self._counts[index] + count_increments[index]
        self._totals[index] = self._totals[index] + total_increments[index]
        assert(self._counts[index] < 2^53 and self._totals[index] < 2^53,
            "BLUE count exceeds Lua's exact integer range")
    end
    self._sys_len = self._sys_len + sys_increment
    self._ref_len = self._ref_len + ref_increment
    return self
end

local function my_log(value)
    if value == 0 then return -9999999999 end
    return math.log(value)
end

function bleu_methods:compute()
    local order = self._order
    local correct, total = {}, {}
    for index = 1, order do correct[index], total[index] = self._counts[index], self._totals[index] end
    local sys_len, ref_len = self._sys_len, self._ref_len
    local bp = 1
    if sys_len < ref_len then
        bp = sys_len > 0 and math.exp(1 - ref_len / sys_len) or 0
    end
    local precisions = {}
    for index = 1, order do precisions[index] = 0 end
    local any_correct = false
    for index = 1, order do if correct[index] > 0 then any_correct = true end end
    if not any_correct then
        return { score = 0, precisions = precisions, bp = bp, sys_len = sys_len, ref_len = ref_len,
            counts = correct, totals = total }
    end
    local method, value = self._smooth_method, self._smooth_value
    local smooth_mteval, effective = 1, order
    for n = 1, order do
        if method == "add-k" and n > 1 then
            correct[n] = correct[n] + value
            total[n] = total[n] + value
        end
        if total[n] == 0 then break end
        if self._effective_order then effective = n end
        if correct[n] == 0 then
            if method == "exp" then
                smooth_mteval = smooth_mteval * 2
                precisions[n] = 100 / (smooth_mteval * total[n])
            elseif method == "floor" then
                precisions[n] = 100 * value / total[n]
            end
        else
            precisions[n] = 100 * correct[n] / total[n]
        end
    end
    local sum = 0
    for index = 1, effective do sum = sum + my_log(precisions[index]) end
    local score = bp * math.exp(sum / effective)
    return { score = score, precisions = precisions, bp = bp, sys_len = sys_len, ref_len = ref_len,
        counts = correct, totals = total }
end

function bleu_methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    for index = 1, self._order do self._counts[index], self._totals[index] = 0, 0 end
    self._sys_len, self._ref_len = 0, 0
    return self
end

-- ROUGE ---------------------------------------------------------------------

local rouge_methods = {}
local rouge_valid_types = { rouge1 = true, rouge2 = true, rougeL = true, rougeLsum = true }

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
        assert(type(name) == "string" and rouge_valid_types[name],
            "rouge rouge_types entries must be rouge1, rouge2, rougeL, or rougeLsum")
        assert(not seen[name], "rouge rouge_types contains duplicate: " .. name)
        seen[name] = true
        selected[#selected + 1] = name
    end
    local use_stemmer = options.use_stemmer
    if use_stemmer == nil then use_stemmer = false end
    assert(type(use_stemmer) == "boolean", "rouge use_stemmer must be a boolean")
    assert(not use_stemmer, "rouge use_stemmer=true is not supported")
    local split_summaries = options.split_summaries
    if split_summaries == nil then split_summaries = false end
    assert(type(split_summaries) == "boolean", "rouge split_summaries must be a boolean")
    assert(not split_summaries, "rouge split_summaries=true is not supported")
    local sums = {}
    for _, name in ipairs(selected) do
        sums[name] = { precision = 0, recall = 0, fmeasure = 0 }
    end
    return setmetatable({ _types = selected, _sums = sums, _count = 0 }, { __index = rouge_methods })
end

local function rouge_tokens(segment)
    local text = segment:lower()
    text = text:gsub("[^a-z0-9]+", " ")
    local tokens = {}
    for token in text:gmatch("%S+") do tokens[#tokens + 1] = token end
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

local function rouge_split_sentences(text)
    local sentences = {}
    for line in (text .. "\n"):gmatch("([^\n]*)\n") do
        if line ~= "" then sentences[#sentences + 1] = line end
    end
    return sentences
end

local function rouge_score_lcs_sum(reference_text, prediction_text)
    local ref_sentences, pred_sentences = {}, {}
    for _, line in ipairs(rouge_split_sentences(reference_text)) do
        ref_sentences[#ref_sentences + 1] = rouge_tokens(line)
    end
    for _, line in ipairs(rouge_split_sentences(prediction_text)) do
        pred_sentences[#pred_sentences + 1] = rouge_tokens(line)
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

local function rouge_scores(reference_text, prediction_text, types)
    local result = {}
    local ref_tokens, pred_tokens = rouge_tokens(reference_text), rouge_tokens(prediction_text)
    for _, name in ipairs(types) do
        if name == "rouge1" then
            result[name] = rouge_score_ngrams(ref_tokens, pred_tokens, 1)
        elseif name == "rouge2" then
            result[name] = rouge_score_ngrams(ref_tokens, pred_tokens, 2)
        elseif name == "rougeL" then
            result[name] = rouge_score_lcs(ref_tokens, pred_tokens)
        else
            result[name] = rouge_score_lcs_sum(reference_text, prediction_text)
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
    for segment = 1, prediction_count do
        local prediction = predictions[segment]
        assert(type(prediction) == "string", "rouge predictions must be strings")
        local targets = check_segment_references(references[segment], segment, "rouge")
        local best = nil
        for _, target in ipairs(targets) do
            local scores = rouge_scores(target, prediction, self._types)
            if best == nil then
                best = scores
            else
                for _, name in ipairs(self._types) do
                    if scores[name].fmeasure > best[name].fmeasure then best[name] = scores[name] end
                end
            end
        end
        for _, name in ipairs(self._types) do
            additions[name].precision = additions[name].precision + best[name].precision
            additions[name].recall = additions[name].recall + best[name].recall
            additions[name].fmeasure = additions[name].fmeasure + best[name].fmeasure
        end
    end
    for _, name in ipairs(self._types) do
        local sum = self._sums[name]
        sum.precision = sum.precision + additions[name].precision
        sum.recall = sum.recall + additions[name].recall
        sum.fmeasure = sum.fmeasure + additions[name].fmeasure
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

function rouge_methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    for _, name in ipairs(self._types) do
        self._sums[name] = { precision = 0, recall = 0, fmeasure = 0 }
    end
    self._count = 0
    return self
end

function text.rouge(options)
    return new_rouge(options)
end

function text.perplexity(options)
    return new_perplexity(options)
end

function text.bleu(options)
    return new_bleu(options)
end

return text
