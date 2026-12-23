-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local tensor = require("snowmoon.core.tensor")
local order = require("snowmoon.ops.primitives.order")
local softmax = require("snowmoon.ops.composites.softmax")
local constraints = require("snowmoon.generation.constraints")
local runtime = require("snowmoon.generation.runtime")
local processors = require("snowmoon.generation.processors")
local beam = require("snowmoon.generation.beam")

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
local extract_beam_output = beam.extract_output
local reorder_beam_cache = beam.reorder_cache
local add_hypothesis = beam.add_hypothesis
local extend_history = beam.extend_history
local format_beam_output = beam.format_beam_output
local hypotheses_done = beam.hypotheses_done
local new_hypotheses = beam.new_hypotheses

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
        local logits, current_vocab, step_cache = extract_beam_output(raw, rows, device, vocab, config.use_cache)
        if config.use_cache then beam_cache = step_cache end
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
                        if rank <= num_beams
                            and constraints.check_complete(constraint_list, sequence_rows[source_row]) then
                            add_hypothesis(hypotheses[b], sequence_rows[source_row], score,
                                extend_history(histories[source_row], source_row))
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
                    new_histories[dest] = extend_history(histories[all_sources[candidate]],
                        all_sources[candidate])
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
            reorder_beam_cache(beam_cache, new_sources)
        end
        if stopped then break end
    end

    local final_rows = token_rows(sequences)
    local selected_tokens, selected_scores, selected_indices = {}, {}, {}
    for b = 1, batch do
        local satisfied, unsatisfied = {}, {}
        local order_counter = 0
        for _, beam in ipairs(hypotheses[b].beams) do
            order_counter = order_counter + 1
            satisfied[#satisfied + 1] = { score = beam.score, tokens = beam.tokens,
                beam_indices = beam.beam_indices, order = order_counter }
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
                local item = { score = score, tokens = copy, beam_indices = histories[row],
                    order = order_counter }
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
            selected_indices[out] = chosen[rank].beam_indices
        end
    end
    local sequences_out, sequences_scores_out, beam_indices_out = format_beam_output(selected_tokens,
        selected_scores, config, token_dtype, device, selected_indices)
    local result = { sequences = sequences_out, sequences_scores = sequences_scores_out }
    if config.output_beam_indices then result.beam_indices = beam_indices_out end
    if scores_out ~= nil then result.scores = scores_out end
    return result
end

return {
    run_constrained_beam = run_constrained_beam,
}
