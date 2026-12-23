-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local tensor = require("snowmoon.core.tensor")
local indexed = require("snowmoon.ops.primitives.indexed")
local concat = require("snowmoon.ops.primitives.concat").concat
local order = require("snowmoon.ops.primitives.order")
local softmax = require("snowmoon.ops.composites.softmax")
local config = require("snowmoon.generation.config")
local runtime = require("snowmoon.generation.runtime")
local processors = require("snowmoon.generation.processors")
local beam = require("snowmoon.generation.beam")

local needs_sequence_rows = config.needs_sequence_rows
local append_column = runtime.append_column
local append_mask_column = runtime.append_mask_column
local expand_mask = runtime.expand_mask
local extract_logits = runtime.extract_logits
local gather_rows = runtime.gather_rows
local make_context = runtime.make_context
local row_ids_tensor = runtime.row_ids_tensor
local should_stop = runtime.should_stop
local token_rows = runtime.token_rows
local validate_vocab = runtime.validate_vocab
local apply_builtin_processors = processors.apply_builtin_processors
local apply_custom_processors = processors.apply_custom_processors
local extract_beam_output = beam.extract_output
local reorder_beam_cache = beam.reorder_cache
local add_hypothesis = beam.add_hypothesis
local extend_history = beam.extend_history
local finalize_beam_groups = beam.finalize_beam_groups
local hypotheses_done = beam.hypotheses_done
local new_hypotheses = beam.new_hypotheses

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
            model_input:shape()[2], rows, batch, mask, num_beams, num_return, device, num_groups, 1)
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
        local sequence_rows = (needs_sequence_rows(config) or #config.eos_ids > 0)
            and token_rows(sequences) or nil
        local current_tokens = {}
        for row = 1, rows do current_tokens[row] = 0 end
        local new_scores, new_tokens, new_sources, new_histories = {}, {}, {}, {}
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
                        new_histories[dest] = histories[group_base + 1] or {}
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
                                add_hypothesis(hypotheses[b], sequence_rows[source_row], score,
                                    extend_history(histories[source_row], source_row))
                            end
                        elseif next_beam <= group_size then
                            local dest = group_base + next_beam
                            new_scores[dest] = score
                            new_tokens[dest] = token
                            new_sources[dest] = source_row
                            new_histories[dest] = extend_history(histories[source_row], source_row)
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
        histories = new_histories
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
        if not stopped and step < config.budget and config.use_cache then
            reorder_beam_cache(beam_cache, new_sources)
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
    run_group_beam = run_group_beam,
}
