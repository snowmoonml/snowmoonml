-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local prng = require("snowmoon.core.prng")
local tensor = require("snowmoon.core.tensor")
local constraints = require("snowmoon.generation.constraints")

local option_fields = {
    do_sample = true, num_beams = true, num_return_sequences = true,
    num_beam_groups = true, diversity_penalty = true,
    temperature = true, top_k = true, top_p = true, typical_p = true, min_p = true, source = true,
    max_new_tokens = true, max_length = true, min_new_tokens = true, min_length = true,
    eos_token_id = true, pad_token_id = true,
    repetition_penalty = true, frequency_penalty = true, presence_penalty = true,
    no_repeat_ngram_size = true, bad_words_ids = true, suppress_tokens = true,
    begin_suppress_tokens = true, min_tokens_to_keep = true, logit_bias = true,
    forced_bos_token_id = true, forced_eos_token_id = true, forced_tokens = true,
    prefix_allowed_tokens_fn = true, force_words_ids = true,
    length_penalty = true, early_stopping = true,
    use_cache = true, attention_mask = true,
    logits_processor = true, stopping_criteria = true, output_scores = true,
    output_beam_indices = true, streamer = true, row_stopping_criteria = true,
    assistant_model = true, num_assistant_tokens = true,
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

local function parse_logit_bias(value)
    if value == nil or value == false then return {} end
    assert(type(value) == "table" and getmetatable(value) == nil,
        "generation logit_bias must be a table mapping token IDs to biases")
    local entries, seen = {}, {}
    for key, bias in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key < 2^53 and key % 1 == 0,
            "generation logit_bias token ID must be a positive exact integer")
        assert(type(bias) == "number" and bias == bias and math.abs(bias) < math.huge,
            "generation logit_bias values must be finite numbers")
        assert(not seen[key], "generation logit_bias contains duplicate token ID")
        seen[key] = true
        entries[#entries + 1] = { token = key, bias = bias }
    end
    table.sort(entries, function(left, right) return left.token < right.token end)
    return entries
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
    config.output_beam_indices = check_bool(options.output_beam_indices, false,
        "generation output_beam_indices")

    config.temperature = check_finite(default(options.temperature, 1), "generation temperature")
    assert(config.temperature >= 0 and dtype.scalar(config.temperature) < math.huge
        and (config.temperature == 0 or dtype.scalar(config.temperature) > 0),
        "generation temperature must be zero or positive and finite in float32")
    config.top_k = check_integer(default(options.top_k, 0), 0, "generation top_k")
    config.top_p = check_finite(default(options.top_p, 1), "generation top_p")
    assert(config.top_p > 0 and config.top_p <= 1, "generation top_p must be in (0, 1]")
    config.typical_p = check_finite(default(options.typical_p, 1), "generation typical_p")
    assert(config.typical_p > 0 and config.typical_p <= 1, "generation typical_p must be in (0, 1]")
    config.min_p = check_finite(default(options.min_p, 0), "generation min_p")
    assert(config.min_p >= 0 and config.min_p < 1, "generation min_p must be in [0, 1)")
    config.min_tokens_to_keep = check_integer(default(options.min_tokens_to_keep, 1), 1,
        "generation min_tokens_to_keep")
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
    if config.output_beam_indices then
        assert(beam_mode, "output_beam_indices requires num_beams > 1")
    end
    assert(not (group_beam and config.do_sample),
        "diverse beam search cannot be used in sampling mode; set do_sample=false")
    config.streamer = nil
    if options.streamer ~= nil and options.streamer ~= false then
        local streamer = options.streamer
        assert(type(streamer) == "table", "generation streamer must be a table or false")
        for key in pairs(streamer) do
            assert(key == "put" or key == "end", "unknown generation streamer field: " .. tostring(key))
        end
        assert(type(streamer.put) == "function", "generation streamer.put must be a function")
        assert(streamer["end"] == nil or type(streamer["end"]) == "function",
            "generation streamer.end must be a function")
        config.streamer = { put = streamer.put, ["end"] = streamer["end"] }
    end
    if config.streamer ~= nil then
        assert(not beam_mode, "streamer cannot be used with beam search")
    end
    config.row_stopping_criteria = parse_callbacks(options.row_stopping_criteria,
        "generation row_stopping_criteria")
    if #config.row_stopping_criteria > 0 then
        assert(not beam_mode, "row_stopping_criteria cannot be used with beam search")
    end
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
    config.suppress_tokens, config.suppress_lookup =
        parse_token_ids(options.suppress_tokens, "generation suppress_tokens")
    config.begin_suppress_tokens, config.begin_suppress_lookup =
        parse_token_ids(options.begin_suppress_tokens, "generation begin_suppress_tokens")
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
    config.logit_bias = parse_logit_bias(options.logit_bias)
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
    config.assistant_model = options.assistant_model
    if options.assistant_model ~= nil then
        assert(type(options.assistant_model) == "function",
            "generation assistant_model must be a function")
    end
    if options.num_assistant_tokens ~= nil then
        assert(options.assistant_model ~= nil,
            "generation num_assistant_tokens requires assistant_model")
        config.num_assistant_tokens = check_integer(options.num_assistant_tokens, 1,
            "generation num_assistant_tokens")
    else
        config.num_assistant_tokens = 5
    end
    if config.assistant_model ~= nil then
        assert(prompt_rows == 1, "speculative generation requires batch size 1")
        assert(config.num_beams == 1 and config.num_beam_groups == 1 and config.num_return_sequences == 1,
            "speculative generation requires num_beams=1 and num_return_sequences=1")
        assert(not config.do_sample or config.greedy_sampling,
            "speculative generation supports greedy decoding only; set do_sample=false or temperature=0/top_k=1")
        assert(config.streamer == nil, "speculative generation does not support streamer")
        assert(#config.row_stopping_criteria == 0,
            "speculative generation does not support row_stopping_criteria")
        assert(#config.stopping_criteria == 0,
            "speculative generation does not support stopping_criteria")
        assert(#config.logits_processors == 0,
            "speculative generation does not support logits_processor")
        assert(config.repetition_penalty == 1 and config.frequency_penalty == 0
            and config.presence_penalty == 0 and config.no_repeat_ngram_size == 0,
            "speculative generation does not support repetition/frequency/presence/no-repeat penalties")
        assert(#config.bad_words_always == 0 and #config.bad_words_conditional == 0,
            "speculative generation does not support bad_words_ids")
        assert(#config.suppress_tokens == 0 and #config.begin_suppress_tokens == 0,
            "speculative generation does not support suppress token options")
        assert(config.min_tokens_to_keep == 1,
            "speculative generation does not support min_tokens_to_keep")
        assert(#config.logit_bias == 0,
            "speculative generation does not support logit_bias")
        assert(config.forced_bos_id == nil and not config.has_forced_eos
            and #config.forced_tokens == 0,
            "speculative generation does not support forced token options")
        assert(config.prefix_allowed_tokens_fn == nil and not config.constrained_beam,
            "speculative generation does not support prefix/force_words constraints")
        assert(config.min_length == 0 and config.min_new_tokens == 0,
            "speculative generation does not support min_length or min_new_tokens")
    end
    return config
end

local function needs_sequence_rows(config)
    return config.repetition_penalty ~= 1 or config.no_repeat_ngram_size > 0
        or config.frequency_penalty ~= 0 or config.presence_penalty ~= 0
        or #config.bad_words_conditional > 0
end

return {
    check_bool = check_bool,
    check_dense_array = check_dense_array,
    check_finite = check_finite,
    check_integer = check_integer,
    check_positive = check_positive,
    default = default,
    needs_sequence_rows = needs_sequence_rows,
    option_fields = option_fields,
    parse_bad_words_ids = parse_bad_words_ids,
    parse_callbacks = parse_callbacks,
    parse_config = parse_config,
    parse_forced_tokens = parse_forced_tokens,
    parse_token_ids = parse_token_ids,
}
