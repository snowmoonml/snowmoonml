-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local tensor = require("snowmoon.core.tensor")
local order = require("snowmoon.ops.primitives.order")
local softmax = require("snowmoon.ops.composites.softmax")
local config = require("snowmoon.generation.config")
local runtime = require("snowmoon.generation.runtime")
local processors = require("snowmoon.generation.processors")

local needs_sequence_rows = config.needs_sequence_rows
local append_column = runtime.append_column
local append_mask_column = runtime.append_mask_column
local expand_mask = runtime.expand_mask
local extract_logits = runtime.extract_logits
local gather_rows = runtime.gather_rows
local make_context = runtime.make_context
local should_stop = runtime.should_stop
local token_rows = runtime.token_rows
local validate_vocab = runtime.validate_vocab
local apply_builtin_processors = processors.apply_builtin_processors
local apply_custom_processors = processors.apply_custom_processors

local function extract_output(raw, rows, device, expected_vocab, require_cache)
    local logits_value, cache = raw, nil
    if tensor.state(raw) == nil then
        assert(type(raw) == "table", "beam forward must return logits or { logits, cache }")
        for key in pairs(raw) do
            assert(key == "logits" or key == "cache", "unknown beam output field: " .. tostring(key))
        end
        logits_value, cache = raw.logits, raw.cache
    end
    if require_cache then
        assert(cache ~= nil, "cached beam search requires forward to return { logits, cache } with reorder(sources)")
        assert(type(cache) == "function"
            or (type(cache) == "table" and type(cache.reorder) == "function"),
            "beam cache must be a function or support reorder(sources)")
    end
    local logits, vocab = extract_logits(logits_value, rows, device, expected_vocab)
    return logits, vocab, cache
end

local function reorder_cache(cache, sources)
    if type(cache) == "function" then return cache(sources) end
    return cache:reorder(sources)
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

local function extend_history(parent, source_row)
    local copy = {}
    if parent ~= nil then
        for index = 1, #parent do copy[index] = parent[index] end
    end
    copy[#copy + 1] = source_row
    return copy
end

local function add_hypothesis(hyp, tokens, sum_logprobs, beam_indices)
    local length = #tokens
    local score = sum_logprobs / (length ^ hyp.length_penalty)
    if #hyp.beams < hyp.num_beams or score > hyp.worst_score then
        local copy = {}
        for index = 1, length do copy[index] = tonumber(tokens[index]) end
        local indices_copy = nil
        if beam_indices ~= nil then
            indices_copy = {}
            for index = 1, #beam_indices do indices_copy[index] = beam_indices[index] end
        end
        hyp.beams[#hyp.beams + 1] = { score = score, tokens = copy, beam_indices = indices_copy }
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

local function format_beam_output(selected_tokens, selected_scores, config, token_dtype, device, selected_indices)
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
    local flat, index_flat = {}, {}
    if config.output_beam_indices then
        for index = 1, out_rows * output_length do index_flat[index] = 0 end
    end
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
        if config.output_beam_indices then
            local history = selected_indices and selected_indices[row] or {}
            for position = 1, #history do
                local column = config.prompt_length + position
                if column <= output_length then index_flat[offset + column] = history[position] end
            end
        end
    end
    local sequences = tensor.new_indices(flat, { out_rows, output_length },
        { dtype = token_dtype, device = device })
    local scores = tensor.new(selected_scores, { out_rows }, { dtype = "float32", device = device })
    if not config.output_beam_indices then return sequences, scores end
    return sequences, scores, tensor.new_indices(index_flat, { out_rows, output_length },
        { dtype = "int64", device = device })
end

local function finalize_beam_groups(groups, returns_per_group, config, token_dtype, device)
    local selected_tokens, selected_scores, selected_indices = {}, {}, {}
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
            selected_indices[out] = item.beam.beam_indices
        end
    end
    return format_beam_output(selected_tokens, selected_scores, config, token_dtype, device,
        selected_indices)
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
    local histories = {}
    for row = 1, rows do histories[row] = {} end
    local scores_out = config.output_scores and {} or nil
    local vocab = nil
    local time = config.prompt_length
    local beam_cache = nil

    for step = 1, config.budget do
        local model_input = sequences
        if config.use_cache and step > 1 then
            local last = time
            model_input = sequences:slice(2, last, last):contiguous()
        end
        local context = make_context(step, config.prompt_length, step - 1, time,
            model_input:shape()[2], rows, batch, mask, num_beams, num_return, device)
        local raw = forward(model_input, context)
        local logits, current_vocab, step_cache = extract_output(raw, rows, device, vocab, config.use_cache)
        if config.use_cache then beam_cache = step_cache end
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
        local new_scores, new_tokens, new_sources, new_histories = {}, {}, {}, {}
        local current_length = time + 1
        for b = 1, batch do
            local base = (b - 1) * num_beams
            if done[b] then
                assert(config.pad_id ~= nil, "finished beam sequences require pad_token_id")
                for beam = 1, num_beams do
                    new_scores[base + beam] = 0
                    new_tokens[base + beam] = config.pad_id
                    new_sources[base + beam] = base + 1
                    new_histories[base + beam] = histories[base + 1] or {}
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
                            add_hypothesis(hypotheses[b], sequence_rows[source_row], score,
                                extend_history(histories[source_row], source_row))
                        end
                    elseif next_beam <= num_beams then
                        new_scores[base + next_beam] = score
                        new_tokens[base + next_beam] = token
                        new_sources[base + next_beam] = source_row
                        new_histories[base + next_beam] = extend_history(histories[source_row], source_row)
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
        histories = new_histories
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
        if not stopped and step < config.budget and config.use_cache then
            reorder_cache(beam_cache, new_sources)
        end
        if stopped then break end
    end

    local final_rows = token_rows(sequences)
    for b = 1, batch do
        if not done[b] then
            local base = (b - 1) * num_beams
            for beam = 1, num_beams do
                local row = base + beam
                add_hypothesis(hypotheses[b], final_rows[row], beam_scores[row], histories[row])
            end
        end
    end

    local sequences_out, sequences_scores_out, beam_indices_out = finalize_beam_groups(
        hypotheses, num_return, config, token_dtype, device)
    local result = { sequences = sequences_out, sequences_scores = sequences_scores_out }
    if config.output_beam_indices then result.beam_indices = beam_indices_out end
    if scores_out ~= nil then result.scores = scores_out end
    return result
end

return {
    add_hypothesis = add_hypothesis,
    finalize_beam_groups = finalize_beam_groups,
    format_beam_output = format_beam_output,
    hypotheses_done = hypotheses_done,
    new_hypotheses = new_hypotheses,
    extend_history = extend_history,
    extract_output = extract_output,
    reorder_cache = reorder_cache,
    run_beam = run_beam,
}
