-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local tensor = require("snowmoon.core.tensor")
local op = require("snowmoon.ops.registry").call
local indexed = require("snowmoon.ops.primitives.indexed")
local transfer = require("snowmoon.ops.primitives.transfer")
local concat = require("snowmoon.ops.primitives.concat").concat
local order = require("snowmoon.ops.primitives.order")
local random = require("snowmoon.ops.random")
local cumsum = require("snowmoon.ops.primitives.reductions")
local softmax = require("snowmoon.ops.composites.softmax")
local config = require("snowmoon.generation.config")
local runtime = require("snowmoon.generation.runtime")

local check_dense_array = config.check_dense_array
local check_integer = config.check_integer
local check_processed_logits = runtime.check_processed_logits
local row_ids_tensor = runtime.row_ids_tensor
local source_for_draw = runtime.source_for_draw

local function unique_tokens(row)
    local seen, result = {}, {}
    for _, value in ipairs(row) do
        local token = tonumber(value)
        if not seen[token] then
            seen[token] = true
            result[#result + 1] = token
        end
    end
    return result
end

local function apply_repetition_penalty(logits, sequence_rows, penalty, device)
    if penalty == 1 then return logits end
    local parts = {}
    for row = 1, #sequence_rows do
        local unique = unique_tokens(sequence_rows[row])
        local row_logits = logits:slice(1, row, row)
        local indices = row_ids_tensor(unique, { 1, #unique }, device)
        local gathered = indexed.gather(row_logits, 2, indices)
        local adjusted = op("where", op("lt", gathered, 0), gathered * penalty, gathered / penalty)
        parts[row] = indexed.scatter(row_logits, 2, indices, adjusted)
    end
    return concat(parts, 1)
end

local function apply_windowed_penalties(logits, sequence_rows, config, rows, device)
    if config.frequency_penalty == 0 and config.presence_penalty == 0 then return logits end
    assert(sequence_rows ~= nil, "frequency and presence penalties require sequence rows")
    local parts = {}
    for row = 1, rows do
        local tokens = sequence_rows[row]
        local counts, unique = {}, {}
        for index = config.prompt_length + 1, #tokens do
            local token = tokens[index]
            if counts[token] then
                counts[token] = counts[token] + 1
            else
                counts[token] = 1
                unique[#unique + 1] = token
            end
        end
        local row_logits = logits:slice(1, row, row)
        if #unique > 0 then
            local indices = row_ids_tensor(unique, { 1, #unique }, device)
            local gathered = indexed.gather(row_logits, 2, indices)
            local penalties = {}
            for index, token in ipairs(unique) do
                penalties[index] = config.frequency_penalty * counts[token] + config.presence_penalty
            end
            local penalty_tensor = tensor.new(penalties, { 1, #unique },
                { dtype = "float32", device = device })
            row_logits = indexed.scatter(row_logits, 2, indices, gathered - penalty_tensor)
        end
        parts[row] = row_logits
    end
    return concat(parts, 1)
end

local function banned_ngrams(row, ngram_size)
    local length = #row
    if length + 1 < ngram_size then return {} end
    if ngram_size == 1 then return unique_tokens(row) end
    local generated = {}
    local suffix = ngram_size - 1
    for start = 1, length - ngram_size + 1 do
        local key = {}
        for offset = 0, suffix - 1 do key[#key + 1] = tostring(row[start + offset]) end
        key = table.concat(key, ",")
        local bucket = generated[key]
        if bucket == nil then
            bucket = {}
            generated[key] = bucket
        end
        bucket[#bucket + 1] = row[start + suffix]
    end
    local lookup = {}
    for offset = 0, suffix - 1 do lookup[#lookup + 1] = tostring(row[length - suffix + 1 + offset]) end
    lookup = table.concat(lookup, ",")
    local matched = generated[lookup]
    if matched == nil then return {} end
    return unique_tokens(matched)
end

local function apply_no_repeat_ngram(logits, sequence_rows, ngram_size, device)
    if ngram_size <= 0 then return logits end
    local parts = {}
    for row = 1, #sequence_rows do
        local row_logits = logits:slice(1, row, row)
        local banned = banned_ngrams(sequence_rows[row], ngram_size)
        if #banned > 0 then
            local indices = row_ids_tensor(banned, { 1, #banned }, device)
            local values = tensor.full({ 1, #banned }, -math.huge, { dtype = "float32", device = device })
            row_logits = indexed.scatter(row_logits, 2, indices, values)
        end
        parts[row] = row_logits
    end
    return concat(parts, 1)
end

local function apply_min_length(logits, eos_ids, rows, block, device)
    if not block or #eos_ids == 0 then return logits end
    local values = {}
    for _ = 1, rows do
        for _, id in ipairs(eos_ids) do values[#values + 1] = id end
    end
    local indices = row_ids_tensor(values, { rows, #eos_ids }, device)
    local fill = tensor.full({ rows, #eos_ids }, -math.huge, { dtype = "float32", device = device })
    return indexed.scatter(logits, 2, indices, fill)
end

local function apply_bad_words(logits, sequence_rows, config, rows, device)
    local always, conditional = config.bad_words_always, config.bad_words_conditional
    if #always == 0 and #conditional == 0 then return logits end
    if #conditional == 0 then return apply_min_length(logits, always, rows, true, device) end
    assert(sequence_rows ~= nil, "bad_words_ids sequence constraints require sequence rows")
    local parts = {}
    for row = 1, rows do
        local lookup, banned = {}, {}
        for _, token in ipairs(always) do
            lookup[token] = true
            banned[#banned + 1] = token
        end
        local tokens = sequence_rows[row]
        for _, spec in ipairs(conditional) do
            local prefix = spec.prefix
            if #tokens >= #prefix then
                local matched = true
                local offset = #tokens - #prefix
                for index = 1, #prefix do
                    if tokens[offset + index] ~= prefix[index] then
                        matched = false
                        break
                    end
                end
                if matched and not lookup[spec.last] then
                    lookup[spec.last] = true
                    banned[#banned + 1] = spec.last
                end
            end
        end
        local row_logits = logits:slice(1, row, row)
        if #banned > 0 then
            local indices = row_ids_tensor(banned, { 1, #banned }, device)
            local values = tensor.full({ 1, #banned }, -math.huge, { dtype = "float32", device = device })
            row_logits = indexed.scatter(row_logits, 2, indices, values)
        end
        parts[row] = row_logits
    end
    return concat(parts, 1)
end

local function apply_prefix_constraint(logits, sequences, config, rows, device, time, context, rows_per_batch)
    local callback = config.prefix_allowed_tokens_fn
    if callback == nil then return logits end
    local vocab = logits:shape()[2]
    local parts, all_allowed = {}, true
    for row = 1, rows do
        local batch_id = math.floor((row - 1) / rows_per_batch) + 1
        local row_tokens = transfer.contiguous(sequences:slice(1, row, row)):reshape({ time })
        local allowed = callback(batch_id, row_tokens, context)
        local length = check_dense_array(allowed, "prefix_allowed_tokens_fn result")
        assert(length > 0, "prefix_allowed_tokens_fn returned no allowed tokens for batch " .. batch_id)
        local lookup, unique = {}, {}
        for index = 1, length do
            local token = check_integer(allowed[index], 1, "prefix_allowed_tokens_fn token")
            assert(token <= vocab, "prefix_allowed_tokens_fn token exceeds vocabulary size: " .. token)
            if not lookup[token] then
                lookup[token] = true
                unique[#unique + 1] = token
            end
        end
        local row_logits = logits:slice(1, row, row)
        if #unique == vocab then
            parts[row] = row_logits
        else
            all_allowed = false
            local mask = tensor.full({ 1, vocab + 1 }, 0, { dtype = "float32", device = device })
            local indices = row_ids_tensor(unique, { 1, #unique }, device)
            local ones = tensor.full({ 1, #unique }, 1, { dtype = "float32", device = device })
            mask = indexed.scatter(mask, 2, indices, ones):slice(2, 1, vocab)
            parts[row] = op("where", op("le", 0.5, mask), row_logits, -math.huge)
        end
    end
    if all_allowed then return logits end
    return concat(parts, 1)
end

local function force_token_scores(scores, ids, rows, device)
    local vocab = scores:shape()[2]
    local result = tensor.full({ rows, vocab }, -math.huge, { dtype = "float32", device = device })
    local values = {}
    for _ = 1, rows do
        for _, id in ipairs(ids) do values[#values + 1] = id end
    end
    local indices = row_ids_tensor(values, { rows, #ids }, device)
    local zeros = tensor.full({ rows, #ids }, 0, { dtype = "float32", device = device })
    return indexed.scatter(result, 2, indices, zeros)
end

local function apply_logit_bias(logits, entries, vocab, device)
    if #entries == 0 then return logits end
    local values = {}
    for index = 1, vocab do values[index] = 0 end
    for _, entry in ipairs(entries) do
        assert(entry.token <= vocab, "generation logit_bias token exceeds vocabulary size")
        values[entry.token] = values[entry.token] + entry.bias
    end
    local bias = tensor.new(values, { 1, vocab }, { dtype = logits:dtype(), device = device })
    return logits + bias
end

local function apply_builtin_processors(logits, sequence_rows, sequences, config, rows, device, time,
    context, rows_per_batch)
    local result = logits
    local step = time - config.prompt_length + 1
    if #config.logit_bias > 0 then
        result = apply_logit_bias(result, config.logit_bias, result:shape()[2], device)
    end
    if config.repetition_penalty ~= 1 then
        result = apply_repetition_penalty(result, sequence_rows, config.repetition_penalty, device)
    end
    if config.frequency_penalty ~= 0 or config.presence_penalty ~= 0 then
        result = apply_windowed_penalties(result, sequence_rows, config, rows, device)
    end
    if config.no_repeat_ngram_size > 0 then
        result = apply_no_repeat_ngram(result, sequence_rows, config.no_repeat_ngram_size, device)
    end
    if #config.bad_words_always > 0 or #config.bad_words_conditional > 0 then
        result = apply_bad_words(result, sequence_rows, config, rows, device)
    end
    if #config.suppress_tokens > 0 then
        result = apply_min_length(result, config.suppress_tokens, rows, true, device)
    end
    if #config.begin_suppress_tokens > 0 and step == 1 then
        result = apply_min_length(result, config.begin_suppress_tokens, rows, true, device)
    end
    local block_eos = time < config.min_length or (time - config.prompt_length) < config.min_new_tokens
    result = apply_min_length(result, config.eos_ids, rows, block_eos, device)
    if config.prefix_allowed_tokens_fn ~= nil then
        result = apply_prefix_constraint(result, sequences, config, rows, device, time, context, rows_per_batch)
    end
    if config.forced_bos_id ~= nil and step == 1 then
        result = force_token_scores(result, { config.forced_bos_id }, rows, device)
    end
    if config.has_forced_eos and time == config.max_total_length - 1 then
        result = force_token_scores(result, config.forced_eos_ids, rows, device)
    end
    local forced = config.forced_tokens[step]
    if type(forced) == "number" then
        result = force_token_scores(result, { forced }, rows, device)
    end
    return result
end

local function apply_custom_processors(processors, input_tensor, logits, context, rows, vocab, device)
    local result = logits
    for index = 1, #processors do
        local next_logits = processors[index](input_tensor, result, context)
        result = check_processed_logits(next_logits, rows, vocab, device,
            "logits_processor[" .. index .. "]")
    end
    return result
end

local function apply_sampling_warper(scores, config, min_keep)
    local result = scores
    if config.temperature ~= 1 then result = result / config.temperature end
    local width = result:shape()[2]
    if config.top_k > 0 then
        local limit = math.min(width, math.max(config.top_k, min_keep))
        if limit < width then
            local top_values = order.topk(result, limit, 2, { dtype = "int64" })
            local threshold = top_values:slice(2, limit, limit)
            result = op("where", op("le", threshold, result), result, -math.huge)
        end
    end
    if config.min_p > 0 then
        local maximum = result:max(2, true)
        local threshold = maximum + math.log(config.min_p)
        result = op("where", op("le", threshold, result), result, -math.huge)
    end
    if config.typical_p < 1 then
        local probabilities = softmax.softmax(result, 2)
        local positive = op("lt", 0, probabilities)
        local safe = op("where", positive, probabilities, 1)
        local log_probabilities = op("log", safe)
        local entropy = -op("where", positive, probabilities * log_probabilities, 0):sum(2, true)
        local typical_scores = op("abs", log_probabilities + entropy)
        local _, order_indices = order.sort(typical_scores, 2, { dtype = "int64" })
        local sorted_probabilities = indexed.gather(probabilities, 2, order_indices)
        local cumulative = cumsum(sorted_probabilities, 2)
        local before = cumulative - sorted_probabilities
        local keep = op("lt", before, config.typical_p)
        local sorted_scores = indexed.gather(result, 2, order_indices)
        local filtered = op("where", keep, sorted_scores, -math.huge)
        if min_keep > 1 and min_keep <= width then
            local top_values = order.topk(result, min_keep, 2, { dtype = "int64" })
            local threshold = top_values:slice(2, min_keep, min_keep)
            local forced = op("le", threshold, sorted_scores)
            filtered = op("where", forced, sorted_scores, filtered)
        end
        result = indexed.scatter(result, 2, order_indices, filtered)
    end
    if config.top_p < 1 then
        local sorted, indices = order.sort(result, 2, { descending = true, dtype = "int64" })
        local probs = softmax.softmax(sorted, 2)
        local cumulative = cumsum(probs, 2)
        local remove = op("le", cumulative, 1 - config.top_p)
        local filtered = op("where", remove, -math.huge, sorted)
        if min_keep > 1 and min_keep <= width then
            local top_values = order.topk(sorted, min_keep, 2, { dtype = "int64" })
            local threshold = top_values:slice(2, min_keep, min_keep)
            local forced = op("le", threshold, sorted)
            filtered = op("where", forced, sorted, filtered)
        end
        result = indexed.scatter(result, 2, indices, filtered)
    end
    return result
end

local function sample_without_replacement(scores, source, step, count, device)
    local batch, width = scores:shape()[1], scores:shape()[2]
    assert(count <= width, "beam sampling requires enough candidate tokens")
    local maximum = scores:max(2, true)
    assert(maximum:isfinite():all():get(),
        "beam sampling candidate scores need a finite maximum in every row")
    local weights = (scores - maximum):exp()
    local row_weights = {}
    for b = 1, batch do row_weights[b] = weights:slice(1, b, b):reshape({ width }) end
    local chosen_rows, chosen_lookup, fallback_scores = {}, {}, {}
    for b = 1, batch do chosen_rows[b], chosen_lookup[b] = {}, {} end
    local zero = tensor.full({ 1 }, 0, { dtype = "float32", device = device })
    local dummy = tensor.full({ 1 }, 1, { dtype = "float32", device = device })
    for draw = 1, count do
        for b = 1, batch do
            local current = row_weights[b]
            local total = tonumber(current:sum(1):get())
            local picked_index
            if total > 0 then
                local picked = random.categorical(current, source_for_draw(source, step, draw, b),
                    { axis = 1, dtype = "int64" })
                picked_index = tonumber(picked:get())
                local index_tensor = tensor.new_indices({ picked_index }, { 1 },
                    { dtype = "int64", device = device })
                row_weights[b] = indexed.scatter(current, 1, index_tensor, zero)
            else
                random.categorical(dummy, source_for_draw(source, step, draw, b),
                    { axis = 1, dtype = "int64" })
                if fallback_scores[b] == nil then
                    local row = scores:slice(1, b, b):reshape({ width }):to_table()
                    local converted = {}
                    for index = 1, width do converted[index] = tonumber(row[index]) end
                    fallback_scores[b] = converted
                end
                local best_score = -math.huge
                for candidate = 1, width do
                    if not chosen_lookup[b][candidate] then
                        local score = fallback_scores[b][candidate]
                        if picked_index == nil or score > best_score then
                            picked_index, best_score = candidate, score
                        end
                    end
                end
                assert(picked_index ~= nil, "beam sampling ran out of unique candidates")
            end
            chosen_rows[b][draw] = picked_index
            chosen_lookup[b][picked_index] = true
        end
    end
    local flat_indices = {}
    for b = 1, batch do
        for draw = 1, count do flat_indices[#flat_indices + 1] = chosen_rows[b][draw] end
    end
    local index_tensor = tensor.new_indices(flat_indices, { batch, count },
        { dtype = "int64", device = device })
    local score_rows = indexed.gather(scores, 2, index_tensor):to_table()
    local sorted_scores, sorted_indices = {}, {}
    for b = 1, batch do
        local row = {}
        for draw = 1, count do
            row[draw] = { score = tonumber(score_rows[b][draw]), index = chosen_rows[b][draw] }
        end
        table.sort(row, function(left, right)
            if left.score == right.score then return left.index < right.index end
            return left.score > right.score
        end)
        local values, indices = {}, {}
        for rank = 1, count do
            values[rank], indices[rank] = row[rank].score, row[rank].index
        end
        sorted_scores[b], sorted_indices[b] = values, indices
    end
    return sorted_scores, sorted_indices
end

return {
    apply_bad_words = apply_bad_words,
    apply_logit_bias = apply_logit_bias,
    apply_builtin_processors = apply_builtin_processors,
    apply_custom_processors = apply_custom_processors,
    apply_min_length = apply_min_length,
    apply_no_repeat_ngram = apply_no_repeat_ngram,
    apply_prefix_constraint = apply_prefix_constraint,
    apply_repetition_penalty = apply_repetition_penalty,
    apply_sampling_warper = apply_sampling_warper,
    apply_windowed_penalties = apply_windowed_penalties,
    banned_ngrams = banned_ngrams,
    force_token_scores = force_token_scores,
    sample_without_replacement = sample_without_replacement,
    unique_tokens = unique_tokens,
}
