-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Cached greedy/sampling generation for a local HuggingFace-style GPT-NeoX directory.
-- Usage: luajit examples/gpt_neox/generate.lua --model DIR --tokenizer-dir DIR --prompt TEXT [options]

local sm = require("snowmoon")
local gpt_neox = require("examples.gpt_neox.gpt_neox_model")
local tensor = require("snowmoon.core.tensor")

local function usage()
    return table.concat({
        "Usage: luajit examples/gpt_neox/generate.lua --model DIR --prompt TEXT [options]",
        "Options:",
        "  --tokenizer-dir DIR   tokenizer directory (default: model directory)",
        "  --context N           override model context length",
        "  --device cpu|cuda     device (default: cpu)",
        "  --precision MODE      float32|float64|bfloat16|bfloat16_activations (default: float32)",
        "  --max-new-tokens N    tokens to generate (default: 32)",
        "  --min-new-tokens N    minimum new tokens before EOS stop (default: 0)",
        "  --temperature T       sampling temperature; 0 = greedy (default: 0)",
        "  --top-k K             top-k filter for sampling; 0 = all (default: 0)",
        "  --top-p P             nucleus probability threshold in (0, 1] (default: 1)",
        "  --min-p P             minimum relative probability in [0, 1) (default: 0)",
        "  --typical-p P         typical sampling mass in (0, 1] (default: 1)",
        "  --repetition-penalty R  penalty applied to repeated logits (default: 1)",
        "  --frequency-penalty F   frequency penalty in [-2, 2] (default: 0)",
        "  --presence-penalty P    presence penalty in [-2, 2] (default: 0)",
        "  --eos-token-id N      override end-of-sequence token ID",
        "  --no-repeat-ngram-size N  block repeated n-grams (default: 0)",
        "  --stop-token-ids LIST  comma-separated extra stop token IDs",
        "  --stop-string TEXT     stop when decoded generated text contains TEXT (repeatable)",
        "  --seed N              deterministic sampling seed (default: 1)",
        "  --help                show this help",
    }, "\n")
end

local function parse_args(argv)
    local options = { device = "cpu", precision = "float32", max_new_tokens = 32, min_new_tokens = 0,
        temperature = 0, top_k = 0, top_p = 1, typical_p = 1, min_p = 0, repetition_penalty = 1,
        frequency_penalty = 0, presence_penalty = 0, no_repeat_ngram_size = 0, seed = 1 }
    local index = 1
    while index <= #argv do
        local key = argv[index]
        if key == "--help" then
            options.help = true
            index = index + 1
        elseif key == "--model" or key == "--prompt" or key == "--tokenizer-dir"
            or key == "--context" or key == "--device" or key == "--precision" or key == "--max-new-tokens"
            or key == "--min-new-tokens"
            or key == "--temperature" or key == "--top-k" or key == "--top-p"
            or key == "--min-p" or key == "--typical-p" or key == "--repetition-penalty"
            or key == "--frequency-penalty" or key == "--presence-penalty"
            or key == "--eos-token-id" or key == "--no-repeat-ngram-size"
            or key == "--stop-token-ids" or key == "--stop-string" or key == "--seed" then
            local value = argv[index + 1]
            assert(value ~= nil, "missing value for " .. key)
            if key == "--model" then options.model = value
            elseif key == "--prompt" then options.prompt = value
            elseif key == "--tokenizer-dir" then options.tokenizer_dir = value
            elseif key == "--context" then options.context = tonumber(value)
            elseif key == "--device" then options.device = value
            elseif key == "--precision" then options.precision = value
            elseif key == "--max-new-tokens" then options.max_new_tokens = tonumber(value)
            elseif key == "--min-new-tokens" then options.min_new_tokens = tonumber(value)
            elseif key == "--temperature" then options.temperature = tonumber(value)
            elseif key == "--top-k" then options.top_k = tonumber(value)
            elseif key == "--top-p" then options.top_p = tonumber(value)
            elseif key == "--min-p" then options.min_p = tonumber(value)
            elseif key == "--typical-p" then options.typical_p = tonumber(value)
            elseif key == "--repetition-penalty" then options.repetition_penalty = tonumber(value)
            elseif key == "--frequency-penalty" then options.frequency_penalty = tonumber(value)
            elseif key == "--presence-penalty" then options.presence_penalty = tonumber(value)
            elseif key == "--eos-token-id" then options.eos_token_id = tonumber(value)
            elseif key == "--no-repeat-ngram-size" then options.no_repeat_ngram_size = tonumber(value)
            elseif key == "--stop-token-ids" then options.stop_token_ids_text = value
            elseif key == "--stop-string" then
                options.stop_strings = options.stop_strings or {}
                options.stop_strings[#options.stop_strings + 1] = value
            elseif key == "--seed" then options.seed = tonumber(value)
            end
            index = index + 2
        else
            error("unknown option: " .. tostring(key), 0)
        end
    end
    return options
end

local function integer(value, label, minimum)
    assert(type(value) == "number" and value >= minimum and value < 2^53 and value % 1 == 0,
        label .. " must be an exact integer >= " .. minimum)
    return value
end

local function last_logits(logits)
    local time = logits:shape()[2]
    return logits:select(1, 1):select(1, time):cast("float32"):to("cpu"):to_table({ flat = true })
end

local function forbid_repeated_ngrams(logits, tokens, size)
    if size <= 0 then return logits end
    local prefix_length = size - 1
    if prefix_length == 0 then
        for _, token in ipairs(tokens) do
            if logits[token] ~= nil then logits[token] = -math.huge end
        end
        return logits
    end
    if #tokens < prefix_length then return logits end
    local prefix = {}
    for index = #tokens - prefix_length + 1, #tokens do prefix[#prefix + 1] = tokens[index] end
    for start = 1, #tokens - size + 1 do
        local match = true
        for offset = 0, prefix_length - 1 do
            if tokens[start + offset] ~= prefix[offset + 1] then match = false break end
        end
        if match then
            local forbidden = tokens[start + size - 1]
            if logits[forbidden] ~= nil then logits[forbidden] = -math.huge end
        end
    end
    return logits
end

local function apply_sampling_penalties(logits, tokens, repetition, frequency, presence)
    if repetition == 1 and frequency == 0 and presence == 0 then return logits end
    local counts = {}
    for _, token in ipairs(tokens) do counts[token] = (counts[token] or 0) + 1 end
    for token, count in pairs(counts) do
        if logits[token] ~= nil then
            local value = logits[token]
            if value == value and value ~= math.huge and value ~= -math.huge then
                if repetition ~= 1 then
                    value = value > 0 and value / repetition or value * repetition
                end
                value = value - frequency * count - presence
                logits[token] = value
            end
        end
    end
    return logits
end

local function sample(logits, temperature, top_k, top_p, typical_p, min_p, random)
    local count = #logits
    if temperature <= 0 then
        local best, best_value = 1, logits[1]
        for index = 2, count do
            if logits[index] > best_value then best, best_value = index, logits[index] end
        end
        return best
    end
    local candidates = {}
    for index = 1, count do
        local value = logits[index]
        if value == value and value ~= math.huge and value ~= -math.huge then
            candidates[#candidates + 1] = { index = index, value = value / temperature }
        end
    end
    assert(#candidates > 0, "generation produced no finite logits")
    table.sort(candidates, function(left, right)
        if left.value == right.value then return left.index < right.index end
        return left.value > right.value
    end)
    if top_k > 0 and #candidates > top_k then
        for index = #candidates, top_k + 1, -1 do candidates[index] = nil end
    end
    local maximum = candidates[1].value
    local total = 0
    for _, candidate in ipairs(candidates) do
        candidate.weight = math.exp(candidate.value - maximum)
        total = total + candidate.weight
    end
    if min_p > 0 then
        local threshold = min_p * candidates[1].weight
        local kept = {}
        for _, candidate in ipairs(candidates) do
            if candidate.weight >= threshold then kept[#kept + 1] = candidate end
        end
        if #kept > 0 then candidates = kept end
    end
    if top_p < 1 then
        local kept_total = 0
        for _, candidate in ipairs(candidates) do kept_total = kept_total + candidate.weight end
        local cutoff = top_p * kept_total
        local cumulative, kept = 0, {}
        for _, candidate in ipairs(candidates) do
            kept[#kept + 1] = candidate
            cumulative = cumulative + candidate.weight
            if cumulative >= cutoff then break end
        end
        candidates = kept
    end
    if typical_p < 1 then
        local total = 0
        for _, candidate in ipairs(candidates) do total = total + candidate.weight end
        local entropy = 0
        for _, candidate in ipairs(candidates) do
            candidate.probability = candidate.weight / total
            if candidate.probability > 0 then
                entropy = entropy - candidate.probability * math.log(candidate.probability)
            end
        end
        for _, candidate in ipairs(candidates) do
            local probability = candidate.probability
            local logp = probability > 0 and math.log(probability) or -math.huge
            candidate.typical = math.abs(entropy + logp)
        end
        table.sort(candidates, function(left, right)
            if left.typical == right.typical then return left.index < right.index end
            return left.typical < right.typical
        end)
        local cumulative, kept = 0, {}
        for _, candidate in ipairs(candidates) do
            kept[#kept + 1] = candidate
            cumulative = cumulative + candidate.probability
            if cumulative >= typical_p then break end
        end
        candidates = kept
    end
    local final_total = 0
    for _, candidate in ipairs(candidates) do final_total = final_total + candidate.weight end
    local draw = random() * final_total
    local cumulative = 0
    for _, candidate in ipairs(candidates) do
        cumulative = cumulative + candidate.weight
        if draw <= cumulative then return candidate.index end
    end
    return candidates[#candidates].index
end

local function parse_stop_ids(text)
    assert(type(text) == "string" and text ~= "", "--stop-token-ids must be comma-separated positive integers")
    local result = {}
    for part in text:gmatch("[^,]+") do
        local value = tonumber(part)
        assert(value ~= nil and value >= 1 and value < 2^53 and value % 1 == 0,
            "--stop-token-ids entries must be positive exact integers")
        result[value] = true
    end
    return result
end

local function run(options)
    assert(type(options.model) == "string" and options.model ~= "", "generate requires --model DIR")
    assert(type(options.prompt) == "string" and options.prompt ~= "", "generate requires --prompt TEXT")
    if options.context ~= nil then integer(options.context, "--context", 1) end
    assert(options.device == "cpu" or options.device == "cuda", "--device must be cpu or cuda")
    assert(options.precision == "float32" or options.precision == "float64"
        or options.precision == "bfloat16" or options.precision == "bfloat16_activations",
        "--precision must be float32, float64, bfloat16, or bfloat16_activations")
    assert(options.precision == "float32" or options.precision == "float64" or options.device == "cuda",
        "--precision " .. options.precision .. " requires --device cuda")
    integer(options.max_new_tokens, "--max-new-tokens", 0)
    integer(options.min_new_tokens, "--min-new-tokens", 0)
    assert(options.min_new_tokens <= options.max_new_tokens,
        "--min-new-tokens cannot exceed --max-new-tokens")
    assert(type(options.temperature) == "number" and options.temperature >= 0 and options.temperature < math.huge,
        "--temperature must be finite and nonnegative")
    integer(options.top_k, "--top-k", 0)
    assert(type(options.top_p) == "number" and options.top_p > 0 and options.top_p <= 1,
        "--top-p must be in (0, 1]")
    assert(type(options.typical_p) == "number" and options.typical_p > 0 and options.typical_p <= 1,
        "--typical-p must be in (0, 1]")
    assert(type(options.min_p) == "number" and options.min_p >= 0 and options.min_p < 1,
        "--min-p must be in [0, 1)")
    assert(type(options.repetition_penalty) == "number" and options.repetition_penalty > 0
        and options.repetition_penalty < math.huge, "--repetition-penalty must be positive and finite")
    assert(type(options.frequency_penalty) == "number" and options.frequency_penalty >= -2
        and options.frequency_penalty <= 2, "--frequency-penalty must be in [-2, 2]")
    assert(type(options.presence_penalty) == "number" and options.presence_penalty >= -2
        and options.presence_penalty <= 2, "--presence-penalty must be in [-2, 2]")
    if options.eos_token_id ~= nil then integer(options.eos_token_id, "--eos-token-id", 1) end
    integer(options.no_repeat_ngram_size, "--no-repeat-ngram-size", 0)
    local stop_ids = options.stop_token_ids_text and parse_stop_ids(options.stop_token_ids_text) or {}
    local stop_strings = options.stop_strings or {}
    for index, text in ipairs(stop_strings) do
        assert(type(text) == "string" and text ~= "", "--stop-string must be a non-empty string")
    end
    integer(options.seed, "--seed", 0)
    local tokenizer = sm.tokenizer.from_pretrained(options.tokenizer_dir or options.model)
    local load_options = { device = options.device }
    if options.precision == "float64" then load_options.dtype = "float64" end
    if options.context ~= nil then load_options.context = options.context end
    local model = gpt_neox.from_pretrained(options.model, load_options)
    local config = assert(rawget(model, "config"), "expected a GPT-NeoX model")
    local prompt_ids = tokenizer:encode(options.prompt)
    assert(#prompt_ids > 0, "prompt encoded to no tokens")
    assert(#prompt_ids <= config.context, "prompt exceeds model context")
    local generated = math.min(options.max_new_tokens, config.context - #prompt_ids)
    assert(options.min_new_tokens <= generated, "--min-new-tokens exceeds available context")
    local function ids_tensor(ids)
        return sm.indices(ids, { 1, #ids }, { device = options.device })
    end
    local cache_dtype = options.precision == "bfloat16_activations" and "bfloat16"
        or (model.config and model.config.dtype) or "float32"
    local caches = {}
    for layer = 1, config.num_hidden_layers do
        caches[layer] = sm.nn.KVCache({ batch = 1, heads = config.num_attention_heads,
            key_depth = config.head_dim, value_depth = config.head_dim,
            capacity = config.context, device = options.device, dtype = cache_dtype })
    end
    local function with_precision(fn)
        if options.precision == "bfloat16" then
            return sm.matmul_precision("bfloat16", function()
                return sm.autocast("bfloat16", fn)
            end)
        elseif options.precision == "bfloat16_activations" then
            return sm.matmul_precision("bfloat16", function()
                return sm.autocast({ activations = "bfloat16" }, fn)
            end)
        end
        return fn()
    end
    local output = {}
    for index = 1, #prompt_ids do output[index] = prompt_ids[index] end
    local prompt_text = tokenizer:decode(prompt_ids)
    local final_text
    local logits = sm.no_grad(function()
        return with_precision(function()
            return model(ids_tensor(prompt_ids), { caches = caches })
        end)
    end)
    local state = options.seed
    local function random()
        state = (state * 1103515245 + 12345) % 2147483648
        return state / 2147483648
    end
    local tokenizer_state = tokenizer:state_dict()
    local eos_token = tokenizer_state.eos_token
    local eos_id = options.eos_token_id or (eos_token and tokenizer:token_to_id(eos_token) or nil)
    if eos_id ~= nil then stop_ids[eos_id] = true end
    for step = 1, generated do
        local values = apply_sampling_penalties(last_logits(logits), output, options.repetition_penalty,
            options.frequency_penalty, options.presence_penalty)
        values = forbid_repeated_ngrams(values, output, options.no_repeat_ngram_size)
        local next_token = sample(values, options.temperature, options.top_k, options.top_p,
            options.typical_p, options.min_p, random)
        output[#output + 1] = next_token
        if #stop_strings > 0 then
            local decoded = tokenizer:decode(output)
            local earliest
            for _, stop in ipairs(stop_strings) do
                local at = decoded:find(stop, #prompt_text + 1, true)
                if at and (earliest == nil or at < earliest) then earliest = at end
            end
            if earliest then final_text = decoded:sub(1, earliest - 1); break end
        end
        if stop_ids[next_token] and step >= options.min_new_tokens then break end
        logits = sm.no_grad(function()
            return with_precision(function()
                return model(ids_tensor({ next_token }), { caches = caches })
            end)
        end)
    end
    io.write(final_text or tokenizer:decode(output), "\n")
end

local options = parse_args(arg)
if options.help then
    io.write(usage(), "\n")
else
    run(options)
end
