-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local tensor = require("snowmoon.core.tensor")
local sample_token = require("snowmoon.ops.token_sampling")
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
local should_stop_rows = runtime.should_stop_rows
local source_for_step = runtime.source_for_step
local stream_end = runtime.stream_end
local stream_put = runtime.stream_put
local token_list = runtime.token_list
local token_rows = runtime.token_rows
local validate_vocab = runtime.validate_vocab
local apply_builtin_processors = processors.apply_builtin_processors
local apply_custom_processors = processors.apply_custom_processors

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
    local final_context = nil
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
                top_k = config.top_k, top_p = config.top_p, typical_p = config.typical_p,
                min_p = config.min_p, min_tokens_to_keep = config.min_tokens_to_keep,
                dtype = token_dtype,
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

        local after_context = make_context(step, config.prompt_length, step, time, time,
            rows, batch, mask, 1, repeats, device)
        final_context = after_context
        stream_put(config, column_tensor, after_context)
        local stopped = #config.stopping_criteria > 0
            and should_stop(config.stopping_criteria, sequences, after_context)
        if not stopped and #config.row_stopping_criteria > 0 then
            local stopped_rows = should_stop_rows(config.row_stopping_criteria, sequences,
                after_context, rows)
            for row = 1, rows do
                if stopped_rows[row] and not finished[row] then
                    finished[row] = true
                    finished_count = finished_count + 1
                end
            end
        end
        local all_finished = finished_count == rows
        if all_finished or stopped then break end
    end
    stream_end(config, final_context)
    local result = { sequences = sequences }
    if scores_out ~= nil then result.scores = scores_out end
    return result
end

return {
    run_search = run_search,
}
