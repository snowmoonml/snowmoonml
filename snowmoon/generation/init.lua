-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local replay = require("snowmoon.core.replay")
local prng = require("snowmoon.core.prng")
local tensor = require("snowmoon.core.tensor")
local tape = require("snowmoon.autograd.tape")
local op = require("snowmoon.ops.registry").call
local indexed = require("snowmoon.ops.primitives.indexed")
local transfer = require("snowmoon.ops.primitives.transfer")
local concat = require("snowmoon.ops.primitives.concat").concat
local order = require("snowmoon.ops.primitives.order")
local random = require("snowmoon.ops.random")
local cumsum = require("snowmoon.ops.primitives.reductions")
local sample_token = require("snowmoon.ops.token_sampling")
local softmax = require("snowmoon.ops.composites.softmax")
local constraints = require("snowmoon.generation.constraints")

local generation = {}

local option_fields = {
    do_sample = true, num_beams = true, num_return_sequences = true,
    num_beam_groups = true, diversity_penalty = true,
    temperature = true, top_k = true, top_p = true, source = true,
    max_new_tokens = true, max_length = true, min_new_tokens = true, min_length = true,
    eos_token_id = true, pad_token_id = true,
    repetition_penalty = true, frequency_penalty = true, presence_penalty = true,
    no_repeat_ngram_size = true, bad_words_ids = true,
    forced_bos_token_id = true, forced_eos_token_id = true, forced_tokens = true,
    prefix_allowed_tokens_fn = true, force_words_ids = true,
    length_penalty = true, early_stopping = true,
    use_cache = true, attention_mask = true,
    logits_processor = true, stopping_criteria = true, output_scores = true,
}

local function default(value, fallback)
    if value == nil then return fallback end
    return value
end

local function check_bool(value, fallback, name)
    local result = default(value, fallback)
    assert(type(result) == "boolean", name .. " must be a boolean")
    return result
end

local function check_integer(value, minimum, name)
    assert(type(value) == "number" and value == value and value < math.huge
        and value >= minimum and value % 1 == 0 and value < 2^53,
        name .. " must be an integer >= " .. tostring(minimum))
    return value
end

local function check_positive(value, name)
    assert(type(value) == "number" and value == value and value > 0 and value < math.huge,
        name .. " must be positive and finite")
    return value
end

local function check_finite(value, name)
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
        name .. " must be finite")
    return value
end

local function parse_token_ids(value, name)
    if value == nil or value == false then return {}, {} end
    local list = {}
    if type(value) == "number" then
        list[1] = check_integer(value, 1, name)
    else
        assert(type(value) == "table" and getmetatable(value) == nil,
            name .. " must be a positive integer or a dense array of positive integers")
        assert(#value > 0, name .. " must not be an empty array")
        for key in pairs(value) do
            assert(type(key) == "number" and key >= 1 and key <= #value and key % 1 == 0,
                name .. " must be a dense array of positive integers")
        end
        for index = 1, #value do list[index] = check_integer(value[index], 1, name) end
    end
    local lookup, unique = {}, {}
    for _, id in ipairs(list) do
        if not lookup[id] then
            lookup[id] = true
            unique[#unique + 1] = id
        end
    end
    return unique, lookup
end

local function check_dense_array(value, name)
    assert(type(value) == "table", name .. " must be a dense array")
    local length = #value
    for key in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key <= length and key % 1 == 0,
            name .. " must be a dense array")
    end
    return length
end

local function parse_bad_words_ids(value, eos_lookup)
    if value == nil or value == false then return {}, {}, {} end
    local length = check_dense_array(value, "generation bad_words_ids")
    assert(length > 0, "generation bad_words_ids must not be an empty array")
    local always, conditional, all_tokens = {}, {}, {}
    local seen_always, seen_conditional = {}, {}
    for index = 1, length do
        local sequence = value[index]
        local sequence_length = check_dense_array(sequence, "generation bad_words_ids entry")
        assert(sequence_length > 0, "generation bad_words_ids entries must not be empty")
        local tokens = {}
        for position = 1, sequence_length do
            tokens[position] = check_integer(sequence[position], 1, "generation bad_words_ids token")
            all_tokens[#all_tokens + 1] = tokens[position]
        end
        if sequence_length == 1 then
            local token = tokens[1]
            if not eos_lookup[token] and not seen_always[token] then
                seen_always[token] = true
                always[#always + 1] = token
            end
        else
            local key = table.concat(tokens, ",")
            if not seen_conditional[key] then
                seen_conditional[key] = true
                local prefix = {}
                for position = 1, sequence_length - 1 do prefix[position] = tokens[position] end
                conditional[#conditional + 1] = { prefix = prefix, last = tokens[sequence_length] }
            end
        end
    end
    return always, conditional, all_tokens
end

local function parse_forced_tokens(value)
    if value == nil or value == false then return {} end
    local length = check_dense_array(value, "generation forced_tokens")
    local result = {}
    for index = 1, length do
        local token = value[index]
        if token ~= false then
            result[index] = check_integer(token, 1, "generation forced_tokens token")
        else
            result[index] = false
        end
    end
    return result
end

local function parse_callbacks(value, name)
    if value == nil then return {} end
    if type(value) == "function" then return { value } end
    assert(type(value) == "table" and getmetatable(value) == nil,
        name .. " must be a function or a dense array of functions")
    for key in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key <= #value and key % 1 == 0,
            name .. " must be a dense array of functions")
    end
    local callbacks = {}
    for index = 1, #value do
        assert(type(value[index]) == "function", name .. " entries must be functions")
        callbacks[index] = value[index]
    end
    return callbacks
end

local function make_context(step, prompt_length, generated, length, input_length, rows, batch,
    attention_mask, num_beams, num_return_sequences, device, num_beam_groups, beam_group)
    return {
        first = step == 1,
        step = step,
        prompt_length = prompt_length,
        generated = generated,
        length = length,
        input_length = input_length,
        rows = rows,
        batch = batch,
        attention_mask = attention_mask,
        num_beams = num_beams,
        num_return_sequences = num_return_sequences,
        num_beam_groups = num_beam_groups or 1,
        beam_group = beam_group or 1,
        device = device,
    }
end

local function extract_logits(value, rows, device, expected_vocab)
    assert(value ~= nil, "generation forward must return logits")
    local state = tensor.state(value)
    assert(state != nil, "generation forward must return a tensor")
    assert(state.buffer.device == device, "generation logits must be on the input device")
    assert(state.buffer.dtype == "float32" or state.buffer.dtype == "bfloat16",
        "generation logits must be float32 or bfloat16")
    local shape = state.shape
    local vocab
    if #shape == 2 then
        assert(shape[1] == rows, "generation logits batch dimension must match model input")
        vocab = shape[2]
    elseif #shape == 3 then
        assert(shape[1] == rows and shape[2] > 0,
            "generation logits shape must be {rows, time, vocab} with positive time")
        vocab = shape[3]
        value = value:select(2, shape[2])
    else
        error("generation logits must have shape {rows, vocab} or {rows, time, vocab}", 2)
    end
    assert(vocab > 0, "generation logits need a nonempty vocabulary")
    if expected_vocab ~= nil then
        assert(vocab == expected_vocab, "generation vocabulary size changed between steps")
    end
    local result = value:detach()
    if result:dtype() == "bfloat16" then result = result:cast("float32") end
    return result:contiguous(), vocab
end

local function check_processed_logits(value, rows, vocab, device, name)
    local state = tensor.state(value)
    assert(state != nil, name .. " must return a tensor")
    assert(#state.shape == 2 and state.shape[1] == rows and state.shape[2] == vocab,
        name .. " must preserve the {rows, vocab} logits shape")
    assert(state.buffer.device == device, name .. " must return logits on the input device")
    assert(state.buffer.dtype == "float32" or state.buffer.dtype == "bfloat16",
        name .. " must return float32 or bfloat16 logits")
    local result = value:detach()
    if result:dtype() == "bfloat16" then result = result:cast("float32") end
    return result:contiguous()
end

local function row_ids_tensor(ids, shape, device)
    return tensor.new_indices(ids, shape, { dtype = "int64", device = device })
end

local function token_rows(value)
    local rows = value:to_table()
    for row = 1, #rows do
        local values = rows[row]
        for index = 1, #values do
            values[index] = assert(tonumber(values[index]), "generation token IDs must be numeric")
        end
    end
    return rows
end

local function token_list(value)
    local values = value:to_table()
    for index = 1, #values do
        values[index] = assert(tonumber(values[index]), "generation token IDs must be numeric")
    end
    return values
end

local function gather_rows(value, source_rows, new_rows)
    local state = tensor.state(value)
    local time = state.shape[2]
    local index = row_ids_tensor(source_rows, { new_rows }, value:device())
    local expanded = index:reshape({ new_rows, 1 }):expand({ new_rows, time })
    return indexed.gather(value, 1, expanded)
end

local function append_column(value, column)
    return concat({ value, column }, 2)
end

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

local function apply_builtin_processors(logits, sequence_rows, sequences, config, rows, device, time,
    context, rows_per_batch)
    local result = logits
    local step = time - config.prompt_length + 1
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

local function source_for_step(source, step)
    if source ~= nil and prng.is_key(source) then return prng.fold_in(source, step) end
    return source
end

local function source_for_draw(source, step, draw, row)
    if source ~= nil and prng.is_key(source) then
        local folded = prng.fold_in(prng.fold_in(source, step), draw)
        if row ~= nil then folded = prng.fold_in(folded, row) end
        return folded
    end
    return source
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

local function should_stop(criteria, input_tensor, context)
    for index = 1, #criteria do
        local result = criteria[index](input_tensor, context)
        assert(type(result) == "boolean", "stopping_criteria[" .. index .. "] must return a boolean")
        if result then return true end
    end
    return false
end

local function parse_config(options, prompt_length, prompt_rows, device)
    assert(options == nil or type(options) == "table", "generation options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(option_fields[key], "unknown generation option: " .. tostring(key))
    end
    local config = { prompt_length = prompt_length }
    config.do_sample = check_bool(options.do_sample, false, "generation do_sample")
    config.num_beams = options.num_beams == nil and 1
        or check_integer(options.num_beams, 1, "generation num_beams")
    config.num_return_sequences = options.num_return_sequences == nil and 1
        or check_integer(options.num_return_sequences, 1, "generation num_return_sequences")
    config.num_beam_groups = options.num_beam_groups == nil and 1
        or check_integer(options.num_beam_groups, 1, "generation num_beam_groups")
    config.diversity_penalty = check_finite(default(options.diversity_penalty, 0),
        "generation diversity_penalty")
    assert(config.diversity_penalty >= 0, "generation diversity_penalty must be nonnegative")
    assert(config.num_beam_groups <= config.num_beams,
        "generation num_beam_groups must be less than or equal to num_beams")
    if config.num_beam_groups > 1 then
        assert(config.num_beams % config.num_beam_groups == 0,
            "generation num_beams must be divisible by num_beam_groups")
    end
    if config.diversity_penalty > 0 and config.num_beam_groups < 2 then
        assert(false, "generation diversity_penalty requires num_beam_groups > 1")
    end
    config.use_cache = check_bool(options.use_cache, false, "generation use_cache")
    config.output_scores = check_bool(options.output_scores, false, "generation output_scores")

    config.temperature = check_finite(default(options.temperature, 1), "generation temperature")
    assert(config.temperature >= 0 and dtype.scalar(config.temperature) < math.huge
        and (config.temperature == 0 or dtype.scalar(config.temperature) > 0),
        "generation temperature must be zero or positive and finite in float32")
    config.top_k = check_integer(default(options.top_k, 0), 0, "generation top_k")
    config.top_p = check_finite(default(options.top_p, 1), "generation top_p")
    assert(config.top_p > 0 and config.top_p <= 1, "generation top_p must be in (0, 1]")
    config.source = options.source
    assert(config.source == nil or prng.is_key(config.source) or prng.is_generator(config.source),
        "generation source must be a random key or generator")

    local greedy_sampling = config.do_sample and (config.temperature == 0 or config.top_k == 1)
    local beam_mode = config.num_beams > 1
    local beam_sampling = beam_mode and config.do_sample and not greedy_sampling
    local group_beam = beam_mode and config.num_beam_groups > 1
    config.greedy_sampling = greedy_sampling
    config.beam_sampling = beam_sampling
    config.group_beam = group_beam
    assert(not (beam_mode and config.use_cache),
        "beam search requires use_cache=false; cached beam reordering is not supported")
    assert(not (group_beam and config.do_sample),
        "diverse beam search cannot be used in sampling mode; set do_sample=false")
    if beam_mode then
        assert(config.num_return_sequences <= config.num_beams,
            "num_return_sequences must be less than or equal to num_beams for beam search")
        if beam_sampling then
            assert(config.source ~= nil,
                "stochastic beam sampling requires a random key or generator in source")
        end
    elseif config.do_sample then
        assert(greedy_sampling or config.source ~= nil,
            "stochastic token sampling requires a random key or generator in source")
    else
        assert(config.num_return_sequences == 1, "num_return_sequences must be 1 when doing greedy search")
    end

    local max_new = options.max_new_tokens
    local max_length = options.max_length
    if max_new ~= nil then
        config.max_new_tokens = check_integer(max_new, 0, "generation max_new_tokens")
    end
    if max_length ~= nil then
        max_length = check_integer(max_length, 1, "generation max_length")
    end
    if config.max_new_tokens ~= nil then
        config.budget = config.max_new_tokens
    elseif max_length ~= nil then
        assert(max_length >= prompt_length, "generation max_length must be at least the prompt length")
        config.budget = max_length - prompt_length
    else
        config.budget = 20
    end
    config.max_total_length = prompt_length + config.budget

    config.min_length = options.min_length == nil and 0
        or check_integer(options.min_length, 0, "generation min_length")
    config.min_new_tokens = options.min_new_tokens == nil and 0
        or check_integer(options.min_new_tokens, 0, "generation min_new_tokens")
    assert(config.min_length <= config.max_total_length,
        "generation min_length cannot exceed the maximum total length")
    assert(config.min_new_tokens <= config.budget,
        "generation min_new_tokens cannot exceed max_new_tokens")

    config.eos_ids, config.eos_lookup = parse_token_ids(options.eos_token_id, "generation eos_token_id")
    local pad_id
    if options.pad_token_id ~= nil and options.pad_token_id ~= false then
        pad_id = check_integer(options.pad_token_id, 1, "generation pad_token_id")
    end
    if pad_id == nil and #config.eos_ids > 0 then pad_id = config.eos_ids[1] end
    config.pad_id = pad_id

    config.repetition_penalty = check_positive(default(options.repetition_penalty, 1),
        "generation repetition_penalty")
    config.frequency_penalty = check_finite(default(options.frequency_penalty, 0),
        "generation frequency_penalty")
    assert(config.frequency_penalty >= -2 and config.frequency_penalty <= 2,
        "generation frequency_penalty must be in [-2, 2]")
    config.presence_penalty = check_finite(default(options.presence_penalty, 0),
        "generation presence_penalty")
    assert(config.presence_penalty >= -2 and config.presence_penalty <= 2,
        "generation presence_penalty must be in [-2, 2]")
    config.no_repeat_ngram_size = options.no_repeat_ngram_size == nil and 0
        or check_integer(options.no_repeat_ngram_size, 0, "generation no_repeat_ngram_size")

    config.bad_words_always, config.bad_words_conditional, config.bad_words_tokens =
        parse_bad_words_ids(options.bad_words_ids, config.eos_lookup)
    config.forced_bos_id = nil
    if options.forced_bos_token_id ~= nil and options.forced_bos_token_id ~= false then
        config.forced_bos_id = check_integer(options.forced_bos_token_id, 1,
            "generation forced_bos_token_id")
    end
    config.forced_eos_ids, config.forced_eos_lookup = {}, {}
    config.has_forced_eos = options.forced_eos_token_id ~= nil and options.forced_eos_token_id ~= false
    if config.has_forced_eos then
        config.forced_eos_ids, config.forced_eos_lookup =
            parse_token_ids(options.forced_eos_token_id, "generation forced_eos_token_id")
    end
    config.forced_tokens = parse_forced_tokens(options.forced_tokens)
    if options.prefix_allowed_tokens_fn == nil or options.prefix_allowed_tokens_fn == false then
        config.prefix_allowed_tokens_fn = nil
    else
        assert(type(options.prefix_allowed_tokens_fn) == "function",
            "generation prefix_allowed_tokens_fn must be a function")
        config.prefix_allowed_tokens_fn = options.prefix_allowed_tokens_fn
    end
    config.force_words_constraints = constraints.parse_force_words(options.force_words_ids)
    config.constrained_beam = options.force_words_ids ~= nil and options.force_words_ids ~= false
    if config.constrained_beam then
        assert(config.num_beams > 1, "generation force_words_ids requires num_beams > 1")
        assert(not config.do_sample, "generation force_words_ids requires do_sample=false")
        assert(config.num_beam_groups == 1,
            "generation force_words_ids does not support num_beam_groups > 1")
    end
    if config.forced_bos_id ~= nil and type(config.forced_tokens[1]) == "number"
        and config.forced_tokens[1] ~= config.forced_bos_id then
        assert(false, "generation forced_bos_token_id conflicts with forced_tokens at step 1")
    end
    if config.has_forced_eos and config.budget > 0 then
        local last = config.forced_tokens[config.budget]
        if type(last) == "number" and not config.forced_eos_lookup[last] then
            assert(false, "generation forced_eos_token_id conflicts with forced_tokens at the final step")
        end
        if config.budget == 1 and config.forced_bos_id ~= nil
            and not config.forced_eos_lookup[config.forced_bos_id] then
            assert(false, "generation forced_bos_token_id conflicts with forced_eos_token_id for a one-token budget")
        end
    end

    config.length_penalty = check_finite(default(options.length_penalty, 1), "generation length_penalty")
    local early = default(options.early_stopping, false)
    assert(early == true or early == false or early == "never",
        "generation early_stopping must be a boolean or 'never'")
    config.early_stopping = early

    config.logits_processors = parse_callbacks(options.logits_processor, "generation logits_processor")
    config.stopping_criteria = parse_callbacks(options.stopping_criteria, "generation stopping_criteria")

    local mask = options.attention_mask
    if mask ~= nil then
        local state = tensor.state(mask)
        assert(state ~= nil and #state.shape == 2 and state.shape[1] == prompt_rows
            and state.shape[2] == prompt_length,
            "generation attention_mask must have shape {batch, prompt_length}")
        assert(state.buffer.device == device, "generation attention_mask must be on the input device")
        assert(state.buffer.dtype == "float32" or state.buffer.dtype == "bool",
            "generation attention_mask must be float32 or bool")
    end
    config.attention_mask = mask
    config.prompt_rows = prompt_rows
    config.device = device
    return config
end

local function needs_sequence_rows(config)
    return config.repetition_penalty ~= 1 or config.no_repeat_ngram_size > 0
        or config.frequency_penalty ~= 0 or config.presence_penalty ~= 0
        or #config.bad_words_conditional > 0
end

local function validate_vocab(config, vocab, prompt_values)
    if config.token_dtype == "int32" then
        assert(vocab < 2^31, "generation vocabulary may exceed int32; use int64 input_ids")
    end
    for batch = 1, #prompt_values do
        local row = prompt_values[batch]
        for index = 1, #row do
            assert(row[index] <= vocab,
                "generation prompt token ID exceeds vocabulary size at [" .. batch .. ", " .. index .. "]")
        end
    end
    for _, id in ipairs(config.eos_ids) do
        assert(id <= vocab, "generation eos_token_id exceeds vocabulary size")
    end
    if config.pad_id ~= nil then
        assert(config.pad_id <= vocab, "generation pad_token_id exceeds vocabulary size")
    end
    for _, id in ipairs(config.bad_words_tokens or {}) do
        assert(id <= vocab, "generation bad_words_ids token exceeds vocabulary size")
    end
    if config.forced_bos_id ~= nil then
        assert(config.forced_bos_id <= vocab, "generation forced_bos_token_id exceeds vocabulary size")
    end
    for _, id in ipairs(config.forced_eos_ids) do
        assert(id <= vocab, "generation forced_eos_token_id exceeds vocabulary size")
    end
    for _, id in ipairs(config.forced_tokens) do
        if type(id) == "number" then
            assert(id <= vocab, "generation forced_tokens token exceeds vocabulary size")
        end
    end
    for _, id in ipairs(constraints.collect_tokens(config.force_words_constraints)) do
        assert(id <= vocab, "generation force_words_ids token exceeds vocabulary size")
    end
    if config.num_beams > 1 then
        assert(vocab >= 2, "beam search requires at least two vocabulary entries")
    end
end

local function expand_mask(config, rows)
    local mask = config.attention_mask
    if mask == nil then return nil end
    local repeats = math.floor(rows / config.prompt_rows)
    if repeats == 1 then return mask end
    local source = {}
    for batch = 1, config.prompt_rows do
        for _ = 1, repeats do source[#source + 1] = batch end
    end
    return gather_rows(mask, source, rows)
end

local function append_mask_column(mask, rows, device)
    if mask == nil then return nil end
    local state = tensor.state(mask)
    local name = state.buffer.dtype
    local fill = name == "bool" and false or 0
    local column = tensor.full({ rows, 1 }, fill, { dtype = name, device = device })
    return concat({ mask, column }, 2)
end

local function run_search(forward, input_ids, prompt_values, config)
    local device = config.device
    local token_dtype = config.token_dtype
    local batch = config.prompt_rows
    local repeats = config.num_return_sequences
    local rows = batch * repeats
    local sequences = input_ids
    if repeats > 1 then
        local source = {}
        for b = 1, batch do
            for _ = 1, repeats do source[#source + 1] = b end
        end
        sequences = gather_rows(input_ids, source, rows)
    end
    local mask = expand_mask(config, rows)
    local finished, finished_count = {}, 0
    local vocab = nil
    local scores_out = config.output_scores and {} or nil
    local time = config.prompt_length
    for step = 1, config.budget do
        local model_input
        if config.use_cache and step > 1 then
            local last = time
            model_input = sequences:slice(2, last, last):contiguous()
        else
            model_input = sequences
        end
        local input_length = model_input:shape()[2]
        local context = make_context(step, config.prompt_length, step - 1, time, input_length,
            rows, batch, mask, 1, repeats, device)
        local raw = forward(model_input, context)
        local logits, current_vocab = extract_logits(raw, rows, device, vocab)
        if vocab == nil then
            vocab = current_vocab
            validate_vocab(config, vocab, prompt_values)
        end
        local sequence_rows = needs_sequence_rows(config) and token_rows(sequences) or nil
        local processed = apply_builtin_processors(logits, sequence_rows, sequences, config, rows,
            device, time, context, repeats)
        processed = apply_custom_processors(config.logits_processors, sequences, processed, context,
            rows, vocab, device)
        local processed_max = processed:max(2, true)
        assert(processed_max:isfinite():all():get(),
            "processed token scores need a finite maximum in every row and cannot contain NaN")
        if scores_out ~= nil then scores_out[step] = processed end

        local selected
        if config.do_sample then
            local options = {
                source = source_for_step(config.source, step), temperature = config.temperature,
                top_k = config.top_k, top_p = config.top_p, dtype = token_dtype,
            }
            selected = token_list(sample_token(processed, options))
        else
            selected = token_list(sample_token(processed, { dtype = token_dtype }))
        end
        local column = {}
        for row = 1, rows do
            local token = selected[row]
            if finished[row] then
                token = config.pad_id
                assert(token ~= nil, "finished generation sequences require pad_token_id")
            else
                if config.eos_lookup[token] then
                    finished[row] = true
                    finished_count = finished_count + 1
                end
            end
            column[row] = token
        end
        local column_tensor = tensor.new_indices(column, { rows, 1 },
            { dtype = token_dtype, device = device })
        sequences = append_column(sequences, column_tensor)
        time = time + 1
        mask = append_mask_column(mask, rows, device)

        local all_finished = #config.eos_ids > 0 and finished_count == rows
        local after_context = make_context(step, config.prompt_length, step, time, time,
            rows, batch, mask, 1, repeats, device)
        local stopped = #config.stopping_criteria > 0
            and should_stop(config.stopping_criteria, sequences, after_context)
        if all_finished or stopped then break end
    end
    local result = { sequences = sequences }
    if scores_out ~= nil then result.scores = scores_out end
    return result
end

local function new_hypotheses(num_beams, length_penalty, early_stopping, max_length)
    return {
        num_beams = num_beams,
        length_penalty = length_penalty,
        early_stopping = early_stopping,
        max_length = max_length,
        beams = {},
        worst_score = 1e9,
    }
end

local function add_hypothesis(hyp, tokens, sum_logprobs)
    local length = #tokens
    local score = sum_logprobs / (length ^ hyp.length_penalty)
    if #hyp.beams < hyp.num_beams or score > hyp.worst_score then
        local copy = {}
        for index = 1, length do copy[index] = tonumber(tokens[index]) end
        hyp.beams[#hyp.beams + 1] = { score = score, tokens = copy }
        if #hyp.beams > hyp.num_beams then
            local worst = 1
            for index = 2, #hyp.beams do
                if hyp.beams[index].score < hyp.beams[worst].score then worst = index end
            end
            table.remove(hyp.beams, worst)
        end
        local minimum = math.huge
        for index = 1, #hyp.beams do
            if hyp.beams[index].score < minimum then minimum = hyp.beams[index].score end
        end
        hyp.worst_score = minimum
    end
end

local function hypotheses_done(hyp, best_sum_logprobs, current_length)
    if #hyp.beams < hyp.num_beams then return false end
    if hyp.early_stopping == true then return true end
    local highest
    if hyp.early_stopping == false then
        highest = best_sum_logprobs / (current_length ^ hyp.length_penalty)
    elseif hyp.length_penalty > 0 then
        highest = best_sum_logprobs / (hyp.max_length ^ hyp.length_penalty)
    else
        highest = best_sum_logprobs / (current_length ^ hyp.length_penalty)
    end
    return hyp.worst_score >= highest
end

local function format_beam_output(selected_tokens, selected_scores, config, token_dtype, device)
    local out_rows = #selected_tokens
    local max_length, min_length = 0, math.huge
    for row = 1, out_rows do
        local length = #selected_tokens[row]
        if length > max_length then max_length = length end
        if length < min_length then min_length = length end
    end
    local output_length = #config.eos_ids > 0
        and math.min(max_length + 1, config.max_total_length) or max_length
    local pad_id = config.pad_id
    if min_length ~= max_length then
        assert(pad_id ~= nil, "beam search requires pad_token_id for hypotheses of different lengths")
    end
    local flat = {}
    for row = 1, out_rows do
        local tokens = selected_tokens[row]
        local length = #tokens
        local offset = (row - 1) * output_length
        if min_length ~= max_length then
            for index = 1, output_length do flat[offset + index] = pad_id end
        end
        for index = 1, math.min(length, output_length) do flat[offset + index] = tokens[index] end
        if length < output_length then
            assert(#config.eos_ids > 0, "beam search needs eos_token_id for shorter hypotheses")
            flat[offset + length + 1] = config.eos_ids[1]
        end
    end
    return tensor.new_indices(flat, { out_rows, output_length },
            { dtype = token_dtype, device = device }),
        tensor.new(selected_scores, { out_rows }, { dtype = "float32", device = device })
end

local function finalize_beam_groups(groups, returns_per_group, config, token_dtype, device)
    local selected_tokens, selected_scores = {}, {}
    for b = 1, #groups do
        local beams = groups[b].beams
        assert(#beams >= returns_per_group,
            "beam search produced fewer hypotheses than num_return_sequences")
        local ordered = {}
        for index = 1, #beams do ordered[index] = { beam = beams[index], index = index } end
        table.sort(ordered, function(left, right)
            if left.beam.score == right.beam.score then return left.index < right.index end
            return left.beam.score < right.beam.score
        end)
        for rank = 1, returns_per_group do
            local item = ordered[#ordered - rank + 1]
            local out = (b - 1) * returns_per_group + rank
            selected_tokens[out] = item.beam.tokens
            selected_scores[out] = item.beam.score
        end
    end
    return format_beam_output(selected_tokens, selected_scores, config, token_dtype, device)
end

local function run_beam(forward, input_ids, prompt_values, config)
    local device = config.device
    local token_dtype = config.token_dtype
    local batch = config.prompt_rows
    local num_beams = config.num_beams
    local num_return = config.num_return_sequences
    local rows = batch * num_beams
    local expanded = {}
    for b = 1, batch do
        for _ = 1, num_beams do expanded[#expanded + 1] = b end
    end
    local sequences = gather_rows(input_ids, expanded, rows)
    local mask = expand_mask(config, rows)

    local beam_scores = {}
    for b = 1, batch do
        local base = (b - 1) * num_beams
        beam_scores[base + 1] = 0
        for beam = 2, num_beams do beam_scores[base + beam] = -1e9 end
    end
    local hypotheses, done = {}, {}
    for b = 1, batch do
        hypotheses[b] = new_hypotheses(num_beams, config.length_penalty,
            config.early_stopping, config.max_total_length)
        done[b] = false
    end
    local scores_out = config.output_scores and {} or nil
    local vocab = nil
    local time = config.prompt_length

    for step = 1, config.budget do
        local context = make_context(step, config.prompt_length, step - 1, time, time,
            rows, batch, mask, num_beams, num_return, device)
        local raw = forward(sequences, context)
        local logits, current_vocab = extract_logits(raw, rows, device, vocab)
        if vocab == nil then
            vocab = current_vocab
            validate_vocab(config, vocab, prompt_values)
        end
        local maximum = logits:max(2, true)
        assert(maximum:isfinite():all():get(),
            "token logits need a finite maximum in every row and cannot contain NaN")
        local sequence_rows = (needs_sequence_rows(config) or #config.eos_ids > 0)
            and token_rows(sequences) or nil
        local processed = softmax.log_softmax(logits, 2)
        processed = apply_builtin_processors(processed, sequence_rows, sequences, config, rows,
            device, time, context, num_beams)
        processed = apply_custom_processors(config.logits_processors, sequences, processed, context,
            rows, vocab, device)
        local processed_max = processed:max(2, true)
        assert(processed_max:isfinite():all():get(),
            "processed token scores need a finite maximum in every row and cannot contain NaN")
        if scores_out ~= nil then scores_out[step] = processed end

        local beam_tensor = tensor.new(beam_scores, { rows }, { dtype = "float32", device = device })
        local combined = processed + beam_tensor:reshape({ rows, 1 })
        local flattened = combined:reshape({ batch, num_beams * vocab })
        local top_values, top_indices = order.topk(flattened, 2 * num_beams, 2, { dtype = "int64" })
        local value_rows = top_values:to_table()
        local index_rows = token_rows(top_indices)
        local new_scores, new_tokens, new_sources = {}, {}, {}
        local current_length = time + 1
        for b = 1, batch do
            local base = (b - 1) * num_beams
            if done[b] then
                assert(config.pad_id ~= nil, "finished beam sequences require pad_token_id")
                for beam = 1, num_beams do
                    new_scores[base + beam] = 0
                    new_tokens[base + beam] = config.pad_id
                    new_sources[base + beam] = base + 1
                end
            else
                local next_beam = 1
                local indices = index_rows[b]
                local values = value_rows[b]
                for rank = 1, 2 * num_beams do
                    local flat = tonumber(indices[rank])
                    local beam_index = math.floor((flat - 1) / vocab) + 1
                    local token = (flat - 1) % vocab + 1
                    local score = values[rank]
                    local source_row = base + beam_index
                    if config.eos_lookup[token] then
                        if rank <= num_beams then
                            add_hypothesis(hypotheses[b], sequence_rows[source_row], score)
                        end
                    elseif next_beam <= num_beams then
                        new_scores[base + next_beam] = score
                        new_tokens[base + next_beam] = token
                        new_sources[base + next_beam] = source_row
                        next_beam = next_beam + 1
                    end
                    if next_beam > num_beams then break end
                end
                assert(next_beam > num_beams,
                    "beam search could not fill all beams with non-EOS candidates; check eos_token_id and logits")
                if hypotheses_done(hypotheses[b], values[1], current_length) then done[b] = true end
            end
        end
        sequences = gather_rows(sequences, new_sources, rows)
        local token_column = tensor.new_indices(new_tokens, { rows, 1 },
            { dtype = token_dtype, device = device })
        sequences = append_column(sequences, token_column)
        if mask ~= nil then
            mask = append_mask_column(gather_rows(mask, new_sources, rows), rows, device)
        end
        beam_scores = new_scores
        time = time + 1

        local all_done = true
        for b = 1, batch do
            if not done[b] then
                all_done = false
                break
            end
        end
        local stopped = all_done
        if not stopped and #config.stopping_criteria > 0 then
            local after_context = make_context(step, config.prompt_length, step, time, time,
                rows, batch, mask, num_beams, num_return, device)
            stopped = should_stop(config.stopping_criteria, sequences, after_context)
        end
        if stopped then break end
    end

    local final_rows = token_rows(sequences)
    for b = 1, batch do
        if not done[b] then
            local base = (b - 1) * num_beams
            for beam = 1, num_beams do
                local row = base + beam
                add_hypothesis(hypotheses[b], final_rows[row], beam_scores[row])
            end
        end
    end

    local sequences_out, sequences_scores_out = finalize_beam_groups(
        hypotheses, num_return, config, token_dtype, device)
    local result = { sequences = sequences_out, sequences_scores = sequences_scores_out }
    if scores_out ~= nil then result.scores = scores_out end
    return result
end

local function run_constrained_beam(forward, input_ids, prompt_values, config)
    local device = config.device
    local token_dtype = config.token_dtype
    local batch = config.prompt_rows
    local num_beams = config.num_beams
    local num_return = config.num_return_sequences
    local rows = batch * num_beams
    local expanded = {}
    for b = 1, batch do
        for _ = 1, num_beams do expanded[#expanded + 1] = b end
    end
    local sequences = gather_rows(input_ids, expanded, rows)
    local mask = expand_mask(config, rows)
    local constraint_list = config.force_words_constraints

    local beam_scores = {}
    for b = 1, batch do
        local base = (b - 1) * num_beams
        beam_scores[base + 1] = 0
        for beam = 2, num_beams do beam_scores[base + beam] = -1e9 end
    end
    local hypotheses, done = {}, {}
    for b = 1, batch do
        hypotheses[b] = new_hypotheses(num_beams, config.length_penalty,
            config.early_stopping, config.max_total_length)
        done[b] = false
    end
    local scores_out = config.output_scores and {} or nil
    local vocab = nil
    local time = config.prompt_length

    for step = 1, config.budget do
        local context = make_context(step, config.prompt_length, step - 1, time, time,
            rows, batch, mask, num_beams, num_return, device)
        local raw = forward(sequences, context)
        local logits, current_vocab = extract_logits(raw, rows, device, vocab)
        if vocab == nil then
            vocab = current_vocab
            validate_vocab(config, vocab, prompt_values)
        end
        local maximum = logits:max(2, true)
        assert(maximum:isfinite():all():get(),
            "token logits need a finite maximum in every row and cannot contain NaN")
        local sequence_rows = token_rows(sequences)
        local processed = softmax.log_softmax(logits, 2)
        processed = apply_builtin_processors(processed, sequence_rows, sequences, config, rows,
            device, time, context, num_beams)
        processed = apply_custom_processors(config.logits_processors, sequences, processed, context,
            rows, vocab, device)
        local processed_max = processed:max(2, true)
        assert(processed_max:isfinite():all():get(),
            "processed token scores need a finite maximum in every row and cannot contain NaN")
        if scores_out ~= nil then scores_out[step] = processed end

        local beam_tensor = tensor.new(beam_scores, { rows }, { dtype = "float32", device = device })
        local combined = processed + beam_tensor:reshape({ rows, 1 })
        local flattened = combined:reshape({ batch, num_beams * vocab })
        local top_values, top_indices = order.topk(flattened, 2 * num_beams, 2, { dtype = "int64" })
        local value_rows = top_values:to_table()
        local index_rows = token_rows(top_indices)
        local new_scores, new_tokens, new_sources = {}, {}, {}
        local current_length = time + 1

        for b = 1, batch do
            local base = (b - 1) * num_beams
            if done[b] then
                assert(config.pad_id ~= nil, "finished beam sequences require pad_token_id")
                for beam = 1, num_beams do
                    new_scores[base + beam] = 0
                    new_tokens[base + beam] = config.pad_id
                    new_sources[base + beam] = base + 1
                end
            else
                local next_beam = 1
                local indices = index_rows[b]
                local values = value_rows[b]
                for rank = 1, 2 * num_beams do
                    local flat = tonumber(indices[rank])
                    local beam_index = math.floor((flat - 1) / vocab) + 1
                    local token = (flat - 1) % vocab + 1
                    local score = values[rank]
                    local source_row = base + beam_index
                    if config.eos_lookup[token] then
                        if rank <= num_beams
                            and constraints.check_complete(constraint_list, sequence_rows[source_row]) then
                            add_hypothesis(hypotheses[b], sequence_rows[source_row], score)
                        end
                    elseif next_beam <= num_beams then
                        new_scores[base + next_beam] = score
                        new_tokens[base + next_beam] = token
                        new_sources[base + next_beam] = source_row
                        next_beam = next_beam + 1
                    end
                    if next_beam > num_beams then break end
                end
                assert(next_beam > num_beams,
                    "constrained beam search could not fill all beams with non-EOS candidates; check eos_token_id and logits")

                local sent_scores, sent_tokens, sent_sources = {}, {}, {}
                for slot = 1, num_beams do
                    local dest = base + slot
                    sent_scores[slot] = new_scores[dest]
                    sent_tokens[slot] = new_tokens[dest]
                    sent_sources[slot] = new_sources[dest]
                end
                local topk_states, seen_keys = {}, {}
                for slot = 1, num_beams do
                    local source = sent_sources[slot]
                    local tokens = sequence_rows[source]
                    local full = {}
                    for index = 1, #tokens do full[index] = tokens[index] end
                    full[#full + 1] = sent_tokens[slot]
                    seen_keys[table.concat(full, ",")] = true
                    local state = constraints.new_state(constraint_list)
                    state:reset(full)
                    topk_states[slot] = state
                end
                local advance_indices, advance_tokens, advance_scores, advance_states = {}, {}, {}, {}
                for slot = 1, num_beams do
                    local pre_seq = sequence_rows[base + slot]
                    local advance_state = constraints.new_state(constraint_list)
                    advance_state:reset(pre_seq)
                    if not advance_state.completed then
                        local advance = advance_state:advance()
                        if advance ~= nil then
                            for _, token in ipairs(advance) do
                                local new_state = advance_state:copy(true)
                                new_state:add(token)
                                local sequence = {}
                                for index = 1, #pre_seq do sequence[index] = pre_seq[index] end
                                sequence[#sequence + 1] = token
                                local key = table.concat(sequence, ",")
                                if not seen_keys[key] then
                                    seen_keys[key] = true
                                    local row_index = base + slot
                                    advance_indices[#advance_indices + 1] = row_index
                                    advance_tokens[#advance_tokens + 1] = token
                                    advance_scores[#advance_scores + 1] = tonumber(combined:get(row_index, token))
                                    advance_states[#advance_states + 1] = new_state
                                end
                            end
                        end
                    end
                end

                local total = num_beams + #advance_indices
                local all_scores, all_tokens, all_sources, all_banks = {}, {}, {}, {}
                for index = 1, num_beams do
                    all_scores[index] = sent_scores[index]
                    all_tokens[index] = sent_tokens[index]
                    all_sources[index] = sent_sources[index]
                    all_banks[index] = topk_states[index]:get_bank()
                end
                for index = 1, #advance_indices do
                    local slot = num_beams + index
                    all_scores[slot] = advance_scores[index]
                    all_tokens[slot] = advance_tokens[index]
                    all_sources[slot] = advance_indices[index]
                    all_banks[slot] = advance_states[index]:get_bank()
                end
                local candidate_order = {}
                for index = 1, total do candidate_order[index] = index end
                table.sort(candidate_order, function(left, right)
                    if all_banks[left] ~= all_banks[right] then
                        return all_banks[left] > all_banks[right]
                    end
                    if all_scores[left] ~= all_scores[right] then
                        return all_scores[left] > all_scores[right]
                    end
                    return left < right
                end)
                local increments = {}
                local current_bank, counter = nil, -1
                for position = 1, total do
                    local bank = all_banks[candidate_order[position]]
                    if bank == current_bank then
                        counter = counter + 1
                    else
                        current_bank, counter = bank, 0
                    end
                    increments[position] = counter
                end
                local positions = {}
                for position = 1, total do positions[position] = position end
                table.sort(positions, function(left, right)
                    if increments[left] ~= increments[right] then return increments[left] < increments[right] end
                    return left < right
                end)
                for slot = 1, num_beams do
                    local candidate = candidate_order[positions[slot]]
                    local dest = base + slot
                    new_scores[dest] = all_scores[candidate]
                    new_tokens[dest] = all_tokens[candidate]
                    new_sources[dest] = all_sources[candidate]
                end
                if hypotheses_done(hypotheses[b], values[1], current_length) then done[b] = true end
            end
        end

        sequences = gather_rows(sequences, new_sources, rows)
        local token_column = tensor.new_indices(new_tokens, { rows, 1 },
            { dtype = token_dtype, device = device })
        sequences = append_column(sequences, token_column)
        if mask ~= nil then
            mask = append_mask_column(gather_rows(mask, new_sources, rows), rows, device)
        end
        beam_scores = new_scores
        time = time + 1

        local all_done = true
        for b = 1, batch do
            if not done[b] then
                all_done = false
                break
            end
        end
        local stopped = all_done
        if not stopped and #config.stopping_criteria > 0 then
            local after_context = make_context(step, config.prompt_length, step, time, time,
                rows, batch, mask, num_beams, num_return, device)
            stopped = should_stop(config.stopping_criteria, sequences, after_context)
        end
        if stopped then break end
    end

    local final_rows = token_rows(sequences)
    local selected_tokens, selected_scores = {}, {}
    for b = 1, batch do
        local satisfied, unsatisfied = {}, {}
        local order_counter = 0
        for _, beam in ipairs(hypotheses[b].beams) do
            order_counter = order_counter + 1
            satisfied[#satisfied + 1] = { score = beam.score, tokens = beam.tokens, order = order_counter }
        end
        if not done[b] then
            local base = (b - 1) * num_beams
            for beam = 1, num_beams do
                local row = base + beam
                local tokens = final_rows[row]
                local copy = {}
                for index = 1, #tokens do copy[index] = tokens[index] end
                local score = beam_scores[row] / ((#tokens) ^ config.length_penalty)
                order_counter = order_counter + 1
                local item = { score = score, tokens = copy, order = order_counter }
                if constraints.check_complete(constraint_list, tokens) then
                    satisfied[#satisfied + 1] = item
                else
                    unsatisfied[#unsatisfied + 1] = item
                end
            end
        end
        local function sort_hypotheses(list)
            table.sort(list, function(left, right)
                if left.score == right.score then return left.order > right.order end
                return left.score > right.score
            end)
        end
        sort_hypotheses(satisfied)
        sort_hypotheses(unsatisfied)
        local chosen = {}
        if #satisfied >= num_return then
            for rank = 1, num_return do chosen[rank] = satisfied[rank] end
        else
            for index = 1, #satisfied do chosen[#chosen + 1] = satisfied[index] end
            local needed = num_return - #chosen
            for rank = 1, needed do
                assert(unsatisfied[rank] ~= nil,
                    "constrained beam search produced fewer hypotheses than num_return_sequences")
                chosen[#chosen + 1] = unsatisfied[rank]
            end
            sort_hypotheses(chosen)
        end
        for rank = 1, num_return do
            local out = (b - 1) * num_return + rank
            selected_tokens[out] = chosen[rank].tokens
            selected_scores[out] = chosen[rank].score
        end
    end
    local sequences_out, sequences_scores_out = format_beam_output(selected_tokens, selected_scores,
        config, token_dtype, device)
    local result = { sequences = sequences_out, sequences_scores = sequences_scores_out }
    if scores_out ~= nil then result.scores = scores_out end
    return result
end

local function run_beam_sample(forward, input_ids, prompt_values, config)
    local device = config.device
    local token_dtype = config.token_dtype
    local batch = config.prompt_rows
    local num_beams = config.num_beams
    local num_return = config.num_return_sequences
    local rows = batch * num_beams
    local expanded = {}
    for b = 1, batch do
        for _ = 1, num_beams do expanded[#expanded + 1] = b end
    end
    local sequences = gather_rows(input_ids, expanded, rows)
    local mask = expand_mask(config, rows)

    local beam_scores = {}
    for b = 1, batch do
        local base = (b - 1) * num_beams
        beam_scores[base + 1] = 0
        for beam = 2, num_beams do beam_scores[base + beam] = -1e9 end
    end
    local hypotheses, done = {}, {}
    for b = 1, batch do
        hypotheses[b] = new_hypotheses(num_beams, config.length_penalty,
            config.early_stopping, config.max_total_length)
        done[b] = false
    end
    local scores_out = config.output_scores and {} or nil
    local min_keep = math.max(2, #config.eos_ids + 1)
    local vocab = nil
    local time = config.prompt_length

    for step = 1, config.budget do
        local context = make_context(step, config.prompt_length, step - 1, time, time,
            rows, batch, mask, num_beams, num_return, device)
        local raw = forward(sequences, context)
        local logits, current_vocab = extract_logits(raw, rows, device, vocab)
        if vocab == nil then
            vocab = current_vocab
            validate_vocab(config, vocab, prompt_values)
        end
        local maximum = logits:max(2, true)
        assert(maximum:isfinite():all():get(),
            "token logits need a finite maximum in every row and cannot contain NaN")
        local sequence_rows = (needs_sequence_rows(config) or #config.eos_ids > 0)
            and token_rows(sequences) or nil
        local processed = softmax.log_softmax(logits, 2)
        processed = apply_builtin_processors(processed, sequence_rows, sequences, config, rows,
            device, time, context, num_beams)
        processed = apply_custom_processors(config.logits_processors, sequences, processed, context,
            rows, vocab, device)
        local processed_max = processed:max(2, true)
        assert(processed_max:isfinite():all():get(),
            "processed token scores need a finite maximum in every row and cannot contain NaN")
        local warped = apply_sampling_warper(processed, config, min_keep)
        if scores_out ~= nil then scores_out[step] = warped end

        local beam_tensor = tensor.new(beam_scores, { rows }, { dtype = "float32", device = device })
        local combined = warped + beam_tensor:reshape({ rows, 1 })
        local flattened = combined:reshape({ batch, num_beams * vocab })
        local selected_scores, selected_indices = sample_without_replacement(
            flattened, config.source, step, 2 * num_beams, device)
        local new_scores, new_tokens, new_sources = {}, {}, {}
        local current_length = time + 1
        for b = 1, batch do
            local base = (b - 1) * num_beams
            if done[b] then
                assert(config.pad_id ~= nil, "finished beam sequences require pad_token_id")
                for beam = 1, num_beams do
                    new_scores[base + beam] = 0
                    new_tokens[base + beam] = config.pad_id
                    new_sources[base + beam] = base + 1
                end
            else
                local next_beam = 1
                local row_scores = selected_scores[b]
                local row_indices = selected_indices[b]
                for rank = 1, 2 * num_beams do
                    local flat = row_indices[rank]
                    local beam_index = math.floor((flat - 1) / vocab) + 1
                    local token = (flat - 1) % vocab + 1
                    local score = row_scores[rank]
                    local source_row = base + beam_index
                    if config.eos_lookup[token] then
                        if rank <= num_beams then
                            add_hypothesis(hypotheses[b], sequence_rows[source_row], score)
                        end
                    elseif next_beam <= num_beams then
                        new_scores[base + next_beam] = score
                        new_tokens[base + next_beam] = token
                        new_sources[base + next_beam] = source_row
                        next_beam = next_beam + 1
                    end
                    if next_beam > num_beams then break end
                end
                assert(next_beam > num_beams,
                    "beam sampling could not fill all beams with non-EOS candidates; check eos_token_id and logits")
                if hypotheses_done(hypotheses[b], row_scores[1], current_length) then done[b] = true end
            end
        end
        sequences = gather_rows(sequences, new_sources, rows)
        local token_column = tensor.new_indices(new_tokens, { rows, 1 },
            { dtype = token_dtype, device = device })
        sequences = append_column(sequences, token_column)
        if mask ~= nil then
            mask = append_mask_column(gather_rows(mask, new_sources, rows), rows, device)
        end
        beam_scores = new_scores
        time = time + 1

        local all_done = true
        for b = 1, batch do
            if not done[b] then
                all_done = false
                break
            end
        end
        local stopped = all_done
        if not stopped and #config.stopping_criteria > 0 then
            local after_context = make_context(step, config.prompt_length, step, time, time,
                rows, batch, mask, num_beams, num_return, device)
            stopped = should_stop(config.stopping_criteria, sequences, after_context)
        end
        if stopped then break end
    end

    local final_rows = token_rows(sequences)
    for b = 1, batch do
        if not done[b] then
            local base = (b - 1) * num_beams
            for beam = 1, num_beams do
                local row = base + beam
                add_hypothesis(hypotheses[b], final_rows[row], beam_scores[row])
            end
        end
    end
    local sequences_out, sequences_scores_out = finalize_beam_groups(
        hypotheses, num_return, config, token_dtype, device)
    local result = { sequences = sequences_out, sequences_scores = sequences_scores_out }
    if scores_out ~= nil then result.scores = scores_out end
    return result
end

local function run_group_beam(forward, input_ids, prompt_values, config)
    local device = config.device
    local token_dtype = config.token_dtype
    local batch = config.prompt_rows
    local num_beams = config.num_beams
    local num_return = config.num_return_sequences
    local num_groups = config.num_beam_groups
    local group_size = math.floor(num_beams / num_groups)
    local rows = batch * num_beams
    local expanded = {}
    for b = 1, batch do
        for _ = 1, num_beams do expanded[#expanded + 1] = b end
    end
    local sequences = gather_rows(input_ids, expanded, rows)
    local mask = expand_mask(config, rows)

    local beam_scores = {}
    for b = 1, batch do
        for group = 1, num_groups do
            for offset = 1, group_size do
                local index = (b - 1) * num_beams + (group - 1) * group_size + offset
                beam_scores[index] = offset == 1 and 0 or -1e9
            end
        end
    end
    local hypotheses, done = {}, {}
    for b = 1, batch do
        hypotheses[b] = new_hypotheses(num_beams, config.length_penalty,
            config.early_stopping, config.max_total_length)
        done[b] = false
    end
    local scores_out = config.output_scores and {} or nil
    local vocab = nil
    local time = config.prompt_length

    for step = 1, config.budget do
        local context = make_context(step, config.prompt_length, step - 1, time, time,
            rows, batch, mask, num_beams, num_return, device, num_groups, 1)
        local raw = forward(sequences, context)
        local logits, current_vocab = extract_logits(raw, rows, device, vocab)
        if vocab == nil then
            vocab = current_vocab
            validate_vocab(config, vocab, prompt_values)
        end
        local maximum = logits:max(2, true)
        assert(maximum:isfinite():all():get(),
            "token logits need a finite maximum in every row and cannot contain NaN")
        local sequence_rows = (needs_sequence_rows(config) or #config.eos_ids > 0)
            and token_rows(sequences) or nil
        local current_tokens = {}
        for row = 1, rows do current_tokens[row] = 0 end
        local new_scores, new_tokens, new_sources = {}, {}, {}
        local group_processed = {}

        for group = 1, num_groups do
            local group_start = (group - 1) * group_size
            local group_rows = batch * group_size
            local group_indices = {}
            for b = 1, batch do
                local base = (b - 1) * num_beams + group_start
                for offset = 1, group_size do
                    group_indices[#group_indices + 1] = base + offset
                end
            end
            local group_sequences = gather_rows(sequences, group_indices, group_rows)
            local group_logits = gather_rows(logits, group_indices, group_rows)
            local group_probs = softmax.log_softmax(group_logits, 2)
            if config.diversity_penalty > 0 and group_start > 0 then
                local indices_flat, penalty_flat = {}, {}
                for b = 1, batch do
                    local base = (b - 1) * num_beams
                    local previous = {}
                    for row = 1, group_start do previous[row] = current_tokens[base + row] end
                    for _ = 1, group_size do
                        for row = 1, group_start do
                            indices_flat[#indices_flat + 1] = previous[row]
                            penalty_flat[#penalty_flat + 1] = -config.diversity_penalty
                        end
                    end
                end
                local indices_tensor = row_ids_tensor(indices_flat, { group_rows, group_start }, device)
                local penalty_tensor = tensor.new(penalty_flat, { group_rows, group_start },
                    { dtype = "float32", device = device })
                group_probs = indexed.scatter_add(group_probs, 2, indices_tensor, penalty_tensor)
            end
            local group_sequence_rows = nil
            if sequence_rows ~= nil then
                group_sequence_rows = {}
                for index = 1, group_rows do group_sequence_rows[index] = sequence_rows[group_indices[index]] end
            end
            local group_mask = mask ~= nil and gather_rows(mask, group_indices, group_rows) or nil
            local group_context = make_context(step, config.prompt_length, step - 1, time, time,
                group_rows, batch, group_mask, num_beams, num_return, device, num_groups, group)
            local group_built = apply_builtin_processors(group_probs, group_sequence_rows,
                group_sequences, config, group_rows, device, time, group_context, group_size)
            local group_result = apply_custom_processors(config.logits_processors, group_sequences,
                group_built, group_context, group_rows, vocab, device)
            local group_max = group_result:max(2, true)
            assert(group_max:isfinite():all():get(),
                "processed token scores need a finite maximum in every row and cannot contain NaN")
            group_processed[group] = group_result

            local group_beam_scores = {}
            for index = 1, group_rows do group_beam_scores[index] = beam_scores[group_indices[index]] end
            local beam_tensor = tensor.new(group_beam_scores, { group_rows },
                { dtype = "float32", device = device })
            local combined = group_result + beam_tensor:reshape({ group_rows, 1 })
            local flattened = combined:reshape({ batch, group_size * vocab })
            local top_values, top_indices = order.topk(flattened, 2 * group_size, 2, { dtype = "int64" })
            local value_rows = top_values:to_table()
            local index_rows = token_rows(top_indices)
            local current_length = time + 1
            for b = 1, batch do
                local group_base = (b - 1) * num_beams + group_start
                if done[b] then
                    assert(config.pad_id ~= nil, "finished beam sequences require pad_token_id")
                    for offset = 1, group_size do
                        local dest = group_base + offset
                        new_scores[dest] = 0
                        new_tokens[dest] = config.pad_id
                        new_sources[dest] = group_base + 1
                        current_tokens[dest] = config.pad_id
                    end
                else
                    local next_beam = 1
                    local indices = index_rows[b]
                    local values = value_rows[b]
                    for rank = 1, 2 * group_size do
                        local flat = tonumber(indices[rank])
                        local local_beam = math.floor((flat - 1) / vocab) + 1
                        local token = (flat - 1) % vocab + 1
                        local score = values[rank]
                        local local_row = (b - 1) * group_size + local_beam
                        local source_row = group_indices[local_row]
                        if config.eos_lookup[token] then
                            if rank <= group_size then
                                add_hypothesis(hypotheses[b], sequence_rows[source_row], score)
                            end
                        elseif next_beam <= group_size then
                            local dest = group_base + next_beam
                            new_scores[dest] = score
                            new_tokens[dest] = token
                            new_sources[dest] = source_row
                            next_beam = next_beam + 1
                        end
                        if next_beam > group_size then break end
                    end
                    assert(next_beam > group_size,
                        "group beam search could not fill all beams with non-EOS candidates; check eos_token_id and logits")
                    for offset = 1, group_size do
                        local dest = group_base + offset
                        current_tokens[dest] = new_tokens[dest]
                    end
                    if hypotheses_done(hypotheses[b], values[1], current_length) then done[b] = true end
                end
            end
        end

        sequences = gather_rows(sequences, new_sources, rows)
        local token_column = tensor.new_indices(new_tokens, { rows, 1 },
            { dtype = token_dtype, device = device })
        sequences = append_column(sequences, token_column)
        if mask ~= nil then
            mask = append_mask_column(gather_rows(mask, new_sources, rows), rows, device)
        end
        beam_scores = new_scores
        time = time + 1

        if scores_out ~= nil then
            local batch_parts = {}
            for b = 1, batch do
                local group_parts = {}
                local offset = (b - 1) * group_size
                for group = 1, num_groups do
                    group_parts[#group_parts + 1] = group_processed[group]:slice(1,
                        offset + 1, offset + group_size)
                end
                batch_parts[#batch_parts + 1] = concat(group_parts, 1)
            end
            scores_out[step] = concat(batch_parts, 1)
        end

        local all_done = true
        for b = 1, batch do
            if not done[b] then
                all_done = false
                break
            end
        end
        local stopped = all_done
        if not stopped and #config.stopping_criteria > 0 then
            local after_context = make_context(step, config.prompt_length, step, time, time,
                rows, batch, mask, num_beams, num_return, device, num_groups, 1)
            stopped = should_stop(config.stopping_criteria, sequences, after_context)
        end
        if stopped then break end
    end

    local final_rows = token_rows(sequences)
    for b = 1, batch do
        if not done[b] then
            local base = (b - 1) * num_beams
            for beam = 1, num_beams do
                local row = base + beam
                add_hypothesis(hypotheses[b], final_rows[row], beam_scores[row])
            end
        end
    end
    local sequences_out, sequences_scores_out = finalize_beam_groups(
        hypotheses, num_return, config, token_dtype, device)
    local result = { sequences = sequences_out, sequences_scores = sequences_scores_out }
    if scores_out ~= nil then result.scores = scores_out end
    return result
end

function generation.generate(forward, input_ids, options)
    capture.require_eager("generating tokens")
    replay.reject("generating tokens")
    assert(type(forward) == "function", "generation forward must be a function")
    local state = tensor.state(input_ids)
    assert(state ~= nil and #state.shape == 2 and state.shape[1] > 0 and state.shape[2] > 0,
        "generation input_ids must have shape {batch, time} with positive batch and time")
    assert(state.buffer.dtype == "int32" or state.buffer.dtype == "int64",
        "generation input_ids must be int32 or int64")
    input_ids = transfer.contiguous(input_ids)
    state = tensor.state(input_ids)
    local batch, prompt_length = state.shape[1], state.shape[2]
    local device = state.buffer.device
    local prompt_values = token_rows(input_ids)
    for b = 1, #prompt_values do
        local row = prompt_values[b]
        for index = 1, #row do
            local token = row[index]
            assert(type(token) == "number" and token >= 1 and token % 1 == 0 and token < 2^53,
                "generation input_ids must contain positive one-based token IDs")
        end
    end
    local config = parse_config(options, prompt_length, batch, device)
    config.token_dtype = state.buffer.dtype
    return tape.no_grad(function()
        if config.budget == 0 then
            local repeats = config.num_return_sequences
            local rows = batch * repeats
            local sequences = input_ids
            if repeats > 1 then
                local source = {}
                for b = 1, batch do
                    for _ = 1, repeats do source[#source + 1] = b end
                end
                sequences = gather_rows(input_ids, source, rows)
            end
            local result = { sequences = sequences }
            if config.output_scores then result.scores = {} end
            if config.num_beams > 1 then
                local scores = {}
                for index = 1, rows do scores[index] = 0 end
                result.sequences_scores = tensor.new(scores, { rows },
                    { dtype = "float32", device = device })
            end
            return result
        end
        if config.constrained_beam then
            return run_constrained_beam(forward, input_ids, prompt_values, config)
        elseif config.group_beam then
            return run_group_beam(forward, input_ids, prompt_values, config)
        elseif config.num_beams > 1 then
            if config.beam_sampling then
                return run_beam_sample(forward, input_ids, prompt_values, config)
            end
            return run_beam(forward, input_ids, prompt_values, config)
        end
        return run_search(forward, input_ids, prompt_values, config)
    end)
end

return generation
