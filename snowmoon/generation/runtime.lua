-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local prng = require("snowmoon.core.prng")
local tensor = require("snowmoon.core.tensor")
local indexed = require("snowmoon.ops.primitives.indexed")
local concat = require("snowmoon.ops.primitives.concat").concat
local constraints = require("snowmoon.generation.constraints")
local config = require("snowmoon.generation.config")

local check_dense_array = config.check_dense_array

local function make_context(step, prompt_length, generated, length, input_length, rows, batch,
    attention_mask, num_beams, num_return_sequences, device, num_beam_groups, beam_group)
    return {
        first = step == 1,
        prompt = step == 0,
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

local function stream_put(config, value, context)
    if config.streamer ~= nil then config.streamer.put(value, context) end
end

local function stream_end(config, context)
    if config.streamer ~= nil and config.streamer["end"] ~= nil then
        config.streamer["end"](context)
    end
end

local function should_stop_rows(criteria, input_tensor, context, rows)
    local stopped = {}
    for row = 1, rows do stopped[row] = false end
    for index = 1, #criteria do
        local result = criteria[index](input_tensor, context)
        local length = check_dense_array(result,
            "row_stopping_criteria[" .. index .. "] result")
        assert(length == rows,
            "row_stopping_criteria[" .. index .. "] must return one boolean per row")
        for row = 1, rows do
            assert(type(result[row]) == "boolean",
                "row_stopping_criteria[" .. index .. "] result entry " .. row .. " must be a boolean")
            if result[row] then stopped[row] = true end
        end
    end
    return stopped
end

local function should_stop(criteria, input_tensor, context)
    for index = 1, #criteria do
        local result = criteria[index](input_tensor, context)
        assert(type(result) == "boolean", "stopping_criteria[" .. index .. "] must return a boolean")
        if result then return true end
    end
    return false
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
    for _, id in ipairs(config.suppress_tokens or {}) do
        assert(id <= vocab, "generation suppress_tokens token exceeds vocabulary size")
    end
    for _, id in ipairs(config.begin_suppress_tokens or {}) do
        assert(id <= vocab, "generation begin_suppress_tokens token exceeds vocabulary size")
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

return {
    append_column = append_column,
    append_mask_column = append_mask_column,
    check_processed_logits = check_processed_logits,
    expand_mask = expand_mask,
    extract_logits = extract_logits,
    gather_rows = gather_rows,
    make_context = make_context,
    row_ids_tensor = row_ids_tensor,
    should_stop = should_stop,
    should_stop_rows = should_stop_rows,
    source_for_draw = source_for_draw,
    source_for_step = source_for_step,
    stream_end = stream_end,
    stream_put = stream_put,
    token_list = token_list,
    token_rows = token_rows,
    validate_vocab = validate_vocab,
}
