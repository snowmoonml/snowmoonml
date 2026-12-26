-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local tensor = require("snowmoon.core.tensor")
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
local should_stop = runtime.should_stop
local token_rows = runtime.token_rows
local validate_vocab = runtime.validate_vocab
local apply_builtin_processors = processors.apply_builtin_processors
local apply_custom_processors = processors.apply_custom_processors
local extract_beam_output = beam.extract_output
local reorder_beam_cache = beam.reorder_cache
local apply_sampling_warper = processors.apply_sampling_warper
local sample_without_replacement = processors.sample_without_replacement
local add_hypothesis = beam.add_hypothesis
local extend_history = beam.extend_history
local finalize_beam_groups = beam.finalize_beam_groups
local hypotheses_done = beam.hypotheses_done
local new_hypotheses = beam.new_hypotheses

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
    local histories = {}
    for row = 1, rows do histories[row] = {} end
    local scores_out = config.output_scores and {} or nil
    local min_keep = math.max(2, #config.eos_ids + 1, config.min_tokens_to_keep)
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
    run_beam_sample = run_beam_sample,
}
