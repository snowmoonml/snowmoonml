-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local json = require("snowmoon.core.json")
local prng = require("snowmoon.core.prng")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")
local tape = require("snowmoon.autograd.tape")
local dataset = require("snowmoon.eval.dataset")
local classification = require("snowmoon.metrics.classification")
local probabilistic = require("snowmoon.metrics.probabilistic")
local text_errors = require("snowmoon.metrics.text.errors")
local generation = require("snowmoon.generation.init")
local cross_entropy = require("snowmoon.ops.composites.cross_entropy")

local scoring = {}

local function array(values) return setmetatable(values or {}, json.array) end
local function object(values) return setmetatable(values or {}, json.object) end

local function dense_array(value, label, allow_empty)
    assert(type(value) == "table", label .. " must be a dense array")
    local length = #value
    for key in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key <= length and key % 1 == 0,
            label .. " must be a dense array")
    end
    assert(allow_empty or length > 0, label .. " must be non-empty")
    return length
end

local function exact_integer(value, label, minimum)
    assert(type(value) == "number" and value == value and value < 2^53
        and value == math.floor(value) and value >= minimum,
        label .. " must be an exact integer >= " .. tostring(minimum))
    return value
end

local function finite(value, label)
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
        label .. " must be a finite number")
    return value
end

local function new_hash()
    local a, b, length = 0, 0, 0
    local hash = {}
    function hash.feed(text)
        text = tostring(text)
        length = length + #text
        for index = 1, #text do
            local byte = text:byte(index)
            a = (a * 257 + byte) % 2147483647
            b = (b * 65599 + byte) % 2147483629
        end
    end
    function hash.field(value)
        local text = tostring(value)
        hash.feed(#text .. ":" .. text .. ";")
    end
    function hash.finish()
        return ("%d-%d-%d"):format(length, a, b)
    end
    return hash
end

local function dense_tokens(values, label)
    local count = dense_array(values, label)
    local copy = {}
    for index = 1, count do
        copy[index] = exact_integer(values[index], label .. "[" .. index .. "]", 1)
    end
    return copy
end

local function utf8_count(text)
    local count, index, length = 0, 1, #text
    while index <= length do
        local byte = text:byte(index)
        local width = byte < 0x80 and 1 or (byte < 0xE0 and 2 or (byte < 0xF0 and 3 or 4))
        if index + width - 1 > length then width = 1 end
        count, index = count + 1, index + width
    end
    assert(count > 0, "choice character count must be positive")
    return count
end

local function validate_provenance(value)
    if value == nil then return object() end
    assert(type(value) == "table", "eval provenance must be a table")
    local allowed = { checkpoint = true, step = true, decay_stage = true, decay_progress = true }
    local copied = {}
    for key, item in pairs(value) do
        assert(allowed[key], "unknown eval provenance field: " .. tostring(key))
        copied[key] = item
    end
    if copied.checkpoint ~= nil then
        assert(type(copied.checkpoint) == "string" and copied.checkpoint ~= "",
            "eval provenance checkpoint must be a nonempty string")
    end
    if copied.step ~= nil then exact_integer(copied.step, "eval provenance step", 0) end
    if copied.decay_stage ~= nil then
        assert(type(copied.decay_stage) == "string" and copied.decay_stage ~= "",
            "eval provenance decay_stage must be a nonempty string")
    end
    if copied.decay_progress ~= nil then
        finite(copied.decay_progress, "eval provenance decay_progress")
        assert(copied.decay_progress >= 0 and copied.decay_progress <= 1,
            "eval provenance decay_progress must be in [0, 1]")
    end
    return object(copied)
end

local function split_fingerprint(task, split, items)
    local a, b, length = 0, 0, 0
    local function feed(text)
        text = tostring(text)
        length = length + #text
        for index = 1, #text do
            local byte = text:byte(index)
            a = (a * 257 + byte) % 2147483647
            b = (b * 65599 + byte) % 2147483629
        end
    end
    local function field(value)
        local text = tostring(value)
        feed(#text .. ":" .. text .. ";")
    end
    field("eval-split-v1")
    field(task.name)
    field(task.formulation)
    field(split)
    field(#items)
    for _, item in ipairs(items) do
        field(item.id)
        field(item.prompt)
        field(item.mode)
        if item.choices ~= nil then
            field("choices")
            field(#item.choices)
            for _, choice in ipairs(item.choices) do field(choice) end
            field("answer")
            field(item.answer)
        else
            field("target")
            field(item.target)
        end
    end
    return ("%d-%d-%d"):format(length, a, b)
end

local function select_items(task, options)
    assert(type(task) == "table" and type(task.splits) == "table",
        "expected a task created by sm.eval.task")
    local split = options.split
    assert(split == "validation" or split == "test",
        "eval split must be validation or test (train is not an evaluation split)")
    assert(options.allow_final_test == nil or type(options.allow_final_test) == "boolean",
        "allow_final_test must be a boolean")
    local final_test = split == "test"
    if final_test and options.allow_final_test ~= true then
        error("final test split is held out; pass allow_final_test=true explicitly", 0)
    end
    local items = task.splits[split]
    assert(type(items) == "table" and #items > 0, "eval task has no items in split " .. split)
    return items, split, final_test
end

local function task_metadata(task)
    assert(type(task.name) == "string" and task.name ~= "", "eval task name is missing")
    assert(type(task.formulation) == "string", "eval task formulation is missing")
    assert(type(task.model_phase) == "string", "eval task model_phase is missing")
    assert(type(task.long_context) == "string", "eval task long_context is missing")
    return object({
        name = task.name,
        formulation = task.formulation,
        model_phase = task.model_phase,
        long_context = task.long_context,
        exact_match_lowercase = task.exact_match_lowercase == true,
    })
end

local function forward_logits(forward, token_ids, device)
    local input = tensor.new_indices(token_ids, { 1, #token_ids }, { dtype = "int64", device = device })
    local logits = forward(input)
    local state = tensor.state(logits)
    assert(state ~= nil, "eval forward must return a tensor")
    assert(dtype.is_floating(state.buffer.dtype), "eval forward logits must be floating-point")
    assert(state.buffer.device == device, "eval forward logits must stay on the evaluation device")
    assert(#state.shape == 3 and state.shape[1] == 1 and state.shape[2] == #token_ids
        and state.shape[3] >= 1,
        "eval forward logits must have shape {1,time,vocab} matching the input sequence")
    if state.buffer.dtype == "bfloat16" or state.buffer.dtype == "float16" then
        logits = logits:cast("float32")
    end
    return logits:detach(), state.shape[3]
end

local function continuation_logprob(logits, prompt_length, choice_ids, device, index)
    local choice_count = #choice_ids
    local selected = logits:slice(2, prompt_length, prompt_length + choice_count - 1):contiguous()
    assert(selected:isfinite():all():get(), "eval choice " .. tostring(index) .. " forward logits must be finite")
    local targets = tensor.new_indices(choice_ids, { choice_count },
        { dtype = "int64", device = device })
    local total = cross_entropy(selected:reshape({ choice_count, selected:shape()[3] }):cast("float64"),
        targets, { reduction = "sum" }):get()
    local logprob = -total
    assert(logprob == logprob and math.abs(logprob) < math.huge,
        "eval choice " .. tostring(index) .. " token log-probability must be finite")
    return logprob
end

local function group_items(items)
    local modes, present = {}, {}
    for _, result in ipairs(items) do
        if not present[result.mode] then
            present[result.mode] = true
            modes[#modes + 1] = result.mode
        end
    end
    table.sort(modes)
    local groups = { { mode = "all", items = items } }
    for _, mode in ipairs(modes) do
        local subset = {}
        for _, result in ipairs(items) do
            if result.mode == mode then subset[#subset + 1] = result end
        end
        groups[#groups + 1] = { mode = mode, items = subset }
    end
    return groups
end

local function metric_entry(metric, mode, value, count)
    finite(value, "eval metric " .. metric)
    return object({ metric = metric, mode = mode, value = value, count = count })
end

local function compute_cf_metrics(items, choices_count)
    local entries = {}
    for _, group in ipairs(group_items(items)) do
        local subset = group.items
        local count = #subset
        local predicted, predicted_raw, targets = {}, {}, {}
        local probabilities = {}
        local gold_logprob, gold_score = 0, 0
        for index, result in ipairs(subset) do
            predicted[index] = result.predicted_choice
            predicted_raw[index] = result.predicted_raw_choice
            targets[index] = result.answer
            gold_logprob = gold_logprob + result.gold_logprob
            gold_score = gold_score + result.gold_score
            for choice = 1, choices_count do
                probabilities[(index - 1) * choices_count + choice] = result.choice_probabilities[choice]
            end
        end
        local target_tensor = tensor.new_indices(targets, { count }, { dtype = "int64", device = "cpu" })
        local accuracy = classification.accuracy({ num_classes = choices_count })
        accuracy:update(tensor.new_indices(predicted, { count }, { dtype = "int64", device = "cpu" }), target_tensor)
        local raw_accuracy = classification.accuracy({ num_classes = choices_count })
        raw_accuracy:update(tensor.new_indices(predicted_raw, { count }, { dtype = "int64", device = "cpu" }), target_tensor)
        local probability_tensor = tensor.new(probabilities, { count, choices_count },
            { dtype = "float64", device = "cpu" })
        local log_loss = probabilistic.log_loss({ num_classes = choices_count })
        log_loss:update(probability_tensor, target_tensor)
        entries[#entries + 1] = metric_entry("accuracy", group.mode, accuracy:compute(), count)
        entries[#entries + 1] = metric_entry("accuracy_raw", group.mode, raw_accuracy:compute(), count)
        entries[#entries + 1] = metric_entry("choice_log_loss", group.mode, log_loss:compute(), count)
        entries[#entries + 1] = metric_entry("mean_gold_logprob", group.mode, gold_logprob / count, count)
        entries[#entries + 1] = metric_entry("mean_gold_score", group.mode, gold_score / count, count)
    end
    return array(entries)
end

local function compute_fg_metrics(items, lowercase)
    local entries = {}
    for _, group in ipairs(group_items(items)) do
        local subset = group.items
        local count = #subset
        local hypotheses, references, normalized_hypotheses, normalized_references = {}, {}, {}, {}
        local generated_total = 0
        for index, result in ipairs(subset) do
            hypotheses[index] = result.extracted
            references[index] = result.target
            normalized_hypotheses[index] = dataset.normalize_text(result.extracted)
            normalized_references[index] = dataset.normalize_text(result.target)
            generated_total = generated_total + result.generated_tokens
        end
        local exact = text_errors.exact_match({ lowercase = lowercase })
        exact:update(hypotheses, references)
        local normalized = text_errors.exact_match()
        normalized:update(normalized_hypotheses, normalized_references)
        entries[#entries + 1] = metric_entry("exact_match", group.mode, exact:compute(), count)
        entries[#entries + 1] = metric_entry("normalized_exact_match", group.mode, normalized:compute(), count)
        entries[#entries + 1] = metric_entry("mean_generated_tokens", group.mode,
            generated_total / count, count)
    end
    return array(entries)
end

local function seed_summary(metrics, runs)
    local entries = array({})
    for _, metric in ipairs(metrics) do
        local values, count = {}, 0
        for _, run in ipairs(runs) do
            for _, entry in ipairs(run.metrics) do
                if entry.metric == metric.metric and entry.mode == metric.mode then
                    count = count + 1
                    values[count] = entry.value
                end
            end
        end
        assert(count == #runs and count > 0, "eval seed metric matrix is incomplete")
        local mean, minimum, maximum = 0, values[1], values[1]
        for index = 1, count do
            local value = values[index]
            mean = mean + value
            if value < minimum then minimum = value end
            if value > maximum then maximum = value end
        end
        mean = mean / count
        local variance = 0
        for index = 1, count do
            local delta = values[index] - mean
            variance = variance + delta * delta
        end
        entries[#entries + 1] = object({
            metric = metric.metric,
            mode = metric.mode,
            runs = count,
            mean = mean,
            std = math.sqrt(variance / count),
            min = minimum,
            max = maximum,
            spread = maximum - minimum,
        })
    end
    return entries
end

local function check_eager_eval()
    capture.require_eager("evaluating an eval task")
    replay.reject("evaluating an eval task")
end

function scoring.loglikelihood(task, options)
    check_eager_eval()
    assert(type(options) == "table", "eval options must be a table")
    local allowed = { split = true, allow_final_test = true, forward = true, device = true,
        provenance = true, tokenize_choice = true, normalization = true }
    for key in pairs(options) do
        assert(allowed[key], "unknown eval option: " .. tostring(key))
    end
    assert(type(options.forward) == "function", "eval forward must be a function")
    assert(type(options.tokenize_choice) == "function", "CF/MCF eval requires tokenize_choice(prompt, choice)")
    local device = options.device == nil and "cpu" or options.device
    assert(device == "cpu" or device == "cuda", "eval device must be cpu or cuda")
    local normalization = options.normalization == nil and "char" or options.normalization
    assert(normalization == "char" or normalization == "byte" or normalization == "token"
        or normalization == "none", "eval normalization must be char, byte, token, or none")
    local provenance = validate_provenance(options.provenance)
    local metadata = task_metadata(task)
    local items, split, final_test = select_items(task, options)
    local fingerprint = split_fingerprint(task, split, items)
    local choices_count
    local identity = new_hash()
    identity.field("eval-choice-encoded-inputs-v1")
    identity.field(#items)
    local runs = tape.no_grad(function()
        local results = {}
        for _, item in ipairs(items) do
            choices_count = choices_count or #item.choices
            assert(#item.choices == choices_count, "task choices count must be consistent across items")
            local choice_logprobs, choice_scores, probabilities = {}, {}, {}
            local choices, token_counts, char_counts = {}, {}, {}
            local maximum = -math.huge
            for index, choice in ipairs(item.choices) do
                local prompt_ids, choice_ids = options.tokenize_choice(item.prompt, choice)
                prompt_ids = dense_tokens(prompt_ids, "prompt token IDs")
                choice_ids = dense_tokens(choice_ids, "choice token IDs")
                assert(#prompt_ids > 0, "eval prompt token IDs must be non-empty")
                assert(#choice_ids > 0, "eval choice token IDs must be non-empty")
                identity.field(#prompt_ids)
                for _, token in ipairs(prompt_ids) do identity.field(token) end
                identity.field(#choice_ids)
                for _, token in ipairs(choice_ids) do identity.field(token) end
                local combined = {}
                for token = 1, #prompt_ids do combined[#combined + 1] = prompt_ids[token] end
                for token = 1, #choice_ids do combined[#combined + 1] = choice_ids[token] end
                local logits, vocab = forward_logits(options.forward, combined, device)
                for token = 1, #combined do
                    assert(combined[token] <= vocab, "eval input token ID exceeds forward vocabulary")
                end
                local logprob = continuation_logprob(logits, #prompt_ids, choice_ids, device, index)
                assert(logprob == logprob and math.abs(logprob) < math.huge,
                    "eval choice log-probability must be finite")
                local length
                if normalization == "char" then
                    length = utf8_count(choice)
                elseif normalization == "byte" then
                    length = #choice
                elseif normalization == "token" then
                    length = #choice_ids
                else
                    length = 1
                end
                choices[index] = choice
                token_counts[index] = #choice_ids
                char_counts[index] = utf8_count(choice)
                choice_logprobs[index] = logprob
                choice_scores[index] = logprob / length
                if logprob > maximum then maximum = logprob end
            end
            local total = 0
            for index = 1, choices_count do total = total + math.exp(choice_logprobs[index] - maximum) end
            local log_norm = maximum + math.log(total)
            local predicted_choice, predicted_raw_choice = 1, 1
            for index = 1, choices_count do
                probabilities[index] = math.exp(choice_logprobs[index] - log_norm)
                if choice_scores[index] > choice_scores[predicted_choice] then predicted_choice = index end
                if choice_logprobs[index] > choice_logprobs[predicted_raw_choice] then predicted_raw_choice = index end
            end
            local gold_probability = probabilities[item.answer]
            results[#results + 1] = object({
                id = item.id,
                mode = item.mode,
                answer = item.answer,
                choices = array(choices),
                choice_token_counts = array(token_counts),
                choice_character_counts = array(char_counts),
                choice_logprobs = array(choice_logprobs),
                choice_scores = array(choice_scores),
                choice_probabilities = array(probabilities),
                predicted_choice = predicted_choice,
                predicted_raw_choice = predicted_raw_choice,
                correct = predicted_choice == item.answer,
                raw_correct = predicted_raw_choice == item.answer,
                gold_logprob = choice_logprobs[item.answer],
                gold_score = choice_scores[item.answer],
                gold_probability = gold_probability,
                gold_log_loss = -math.log(math.max(gold_probability, 1e-15)),
            })
        end
        return results
    end)
    local run_metrics = compute_cf_metrics(runs, choices_count)
    local run = object({ label = "deterministic", items = array(runs), metrics = run_metrics })
    local run_list = array({ run })
    return object({
        schema = "snowmoon.eval.v1",
        task = metadata,
        split = split,
        split_fingerprint = fingerprint,
        final_test = final_test,
        provenance = provenance,
        settings = object({ normalization = normalization, encoded_input_identity = identity.finish() }),
        runs = run_list,
        metrics = compute_cf_metrics(runs, choices_count),
        seed_summary = array({}),
    })
end

local function generation_array(value)
    local result = array({})
    for index, item in ipairs(value) do
        result[index] = type(item) == "table" and generation_array(item) or item
    end
    return result
end

local function has_callbacks(value)
    return type(value) == "function" or (type(value) == "table" and #value > 0)
end

function scoring.generate(task, options)
    check_eager_eval()
    assert(type(options) == "table", "eval options must be a table")
    local allowed = { split = true, allow_final_test = true, forward = true, device = true,
        provenance = true, encode = true, decode = true, generation_options = true,
        seeds = true, extract = true, recipe_identity = true }
    for key in pairs(options) do
        assert(allowed[key], "unknown eval option: " .. tostring(key))
    end
    assert(type(options.forward) == "function", "eval forward must be a function")
    assert(type(options.encode) == "function", "fg eval requires encode(prompt)")
    assert(type(options.decode) == "function", "fg eval requires decode(token_ids)")
    assert(type(options.generation_options) == "table", "fg eval requires generation_options")
    if options.extract ~= nil then assert(type(options.extract) == "function", "eval extract must be a function") end
    local recipe_identity = options.recipe_identity
    assert(recipe_identity == nil or (type(recipe_identity) == "string" and recipe_identity:match("%S")),
        "fg eval recipe_identity must be a nonempty string")
    local device = options.device == nil and "cpu" or options.device
    assert(device == "cpu" or device == "cuda", "eval device must be cpu or cuda")
    local provenance = validate_provenance(options.provenance)
    local metadata = task_metadata(task)
    local items, split, final_test = select_items(task, options)
    local fingerprint = split_fingerprint(task, split, items)

    local generation_options = {}
    for key, value in pairs(options.generation_options) do generation_options[key] = value end
    assert(generation_options.max_new_tokens ~= nil or generation_options.max_length ~= nil,
        "eval generation_options requires max_new_tokens or max_length")
    local encoded_prompts = {}
    local input_identity = new_hash()
    input_identity.field("eval-generation-encoded-prompts-v1")
    input_identity.field(#items)
    for item_index, item in ipairs(items) do
        local prompt_ids = dense_tokens(options.encode(item.prompt), "encoded prompt token IDs")
        assert(#prompt_ids > 0, "eval prompt token IDs must be non-empty")
        encoded_prompts[item_index] = prompt_ids
        input_identity.field(#prompt_ids)
        for _, token in ipairs(prompt_ids) do input_identity.field(token) end
    end
    if generation_options.num_return_sequences ~= nil then
        assert(generation_options.num_return_sequences == 1,
            "eval free-form generation requires num_return_sequences = 1; use seeds for repeated samples")
    end
    local seeds = nil
    if options.seeds ~= nil then
        local count = dense_array(options.seeds, "eval seeds")
        seeds = {}
        for index = 1, count do
            seeds[index] = exact_integer(options.seeds[index], "eval seeds[" .. index .. "]", 0)
        end
        assert(generation_options.do_sample == true, "eval seeds require generation_options.do_sample = true")
        assert(generation_options.source == nil, "eval seeds cannot be combined with generation_options.source")
    end
    local run_specs
    if seeds ~= nil then
        run_specs = {}
        for index = 1, #seeds do
            run_specs[index] = { label = "seed:" .. tostring(seeds[index]), seed = seeds[index] }
        end
    else
        run_specs = { { label = generation_options.do_sample == true and "stochastic" or "greedy" } }
    end

    local runs = tape.no_grad(function()
        local completed = {}
        for _, spec in ipairs(run_specs) do
            local run_options = {}
            for key, value in pairs(generation_options) do run_options[key] = value end
            if spec.seed ~= nil then run_options.source = prng.key(spec.seed) end
            local results = {}
            for item_index, item in ipairs(items) do
                local prompt_ids = encoded_prompts[item_index]
                local input = tensor.new_indices(prompt_ids, { 1, #prompt_ids },
                    { dtype = "int64", device = device })
                local output = generation.generate(options.forward, input, run_options)
                assert(type(output) == "table" and tensor.state(output.sequences) ~= nil,
                    "generation must return sequences tensor")
                local sequence_state = tensor.state(output.sequences)
                assert(#sequence_state.shape == 2 and sequence_state.shape[1] == 1
                    and sequence_state.shape[2] >= #prompt_ids,
                    "generation sequences must have shape {1,total} and include the prompt")
                local sequence = output.sequences:to_table()[1]
                local generated = {}
                for column = #prompt_ids + 1, #sequence do
                    generated[#generated + 1] = exact_integer(tonumber(sequence[column]),
                        "generated token ID", 1)
                end
                local prediction = options.decode(generated)
                assert(type(prediction) == "string", "eval decode must return a string")
                local extracted = prediction
                if options.extract ~= nil then
                    extracted = options.extract(prediction)
                    assert(type(extracted) == "string", "eval extract must return a string")
                end
                local lowercase = task.exact_match_lowercase == true
                local correct = lowercase and extracted:lower() == item.target:lower()
                    or extracted == item.target
                local normalized_correct = dataset.normalize_text(extracted) == dataset.normalize_text(item.target)
                results[#results + 1] = object({
                    id = item.id,
                    mode = item.mode,
                    target = item.target,
                    prediction = prediction,
                    extracted = extracted,
                    correct = correct,
                    normalized_correct = normalized_correct,
                    generated_tokens = #generated,
                })
            end
            local run_metrics = compute_fg_metrics(results, task.exact_match_lowercase == true)
            local run = object({ label = spec.label, items = array(results), metrics = run_metrics })
            if spec.seed ~= nil then run.seed = spec.seed end
            completed[#completed + 1] = run
        end
        return completed
    end)
    local all_items = {}
    for _, run in ipairs(runs) do
        for _, item in ipairs(run.items) do all_items[#all_items + 1] = item end
    end
    local metrics = compute_fg_metrics(all_items, task.exact_match_lowercase == true)
    local generation_settings = {}
    local scalar_options = {
        "max_new_tokens", "max_length", "min_length", "min_new_tokens", "num_beams",
        "num_beam_groups", "diversity_penalty", "do_sample", "temperature", "top_k", "top_p",
        "typical_p", "min_p", "repetition_penalty", "frequency_penalty", "presence_penalty",
        "no_repeat_ngram_size", "pad_token_id", "eos_token_id", "forced_bos_token_id",
        "forced_eos_token_id", "early_stopping", "use_cache", "output_scores", "output_beam_indices",
        "length_penalty", "num_return_sequences", "min_tokens_to_keep", "num_assistant_tokens",
    }
    for _, key in ipairs(scalar_options) do
        local value = generation_options[key]
        if value ~= nil and type(value) ~= "function" and type(value) ~= "table" then
            generation_settings[key] = value
        end
    end
    for _, key in ipairs({ "eos_token_id", "forced_eos_token_id", "forced_bos_token_id", "pad_token_id",
        "bad_words_ids", "suppress_tokens", "begin_suppress_tokens", "force_words_ids", "forced_tokens" }) do
        local value = generation_options[key]
        if type(value) == "table" then
            generation_settings[key] = generation_array(value)
        end
    end
    if type(generation_options.logit_bias) == "table" then
        local bias = object({})
        for token, value in pairs(generation_options.logit_bias) do
            bias[string.format("%.0f", token)] = value
        end
        generation_settings.logit_bias = bias
    end
    local generation_settings_with_identity = object({
        token_ids = object(generation_settings),
        encoded_input_identity = input_identity.finish(),
        stopping_criteria = has_callbacks(generation_options.stopping_criteria),
        row_stopping_criteria = has_callbacks(generation_options.row_stopping_criteria),
        logits_processors = has_callbacks(generation_options.logits_processor),
        has_prefix_callback = generation_options.prefix_allowed_tokens_fn ~= nil,
        has_attention_mask = generation_options.attention_mask ~= nil,
        has_assistant_model = generation_options.assistant_model ~= nil,
        has_random_source = generation_options.source ~= nil,
    })
    local settings = object({
        seeds = array(seeds or {}),
        exact_match_lowercase = task.exact_match_lowercase == true,
        uses_sampling = generation_options.do_sample == true,
        has_extract = options.extract ~= nil,
        recipe_identity = recipe_identity,
        generation = generation_settings_with_identity,
    })
    return object({
        schema = "snowmoon.eval.v1",
        task = metadata,
        split = split,
        split_fingerprint = fingerprint,
        final_test = final_test,
        provenance = provenance,
        settings = settings,
        runs = array(runs),
        metrics = metrics,
        seed_summary = seeds ~= nil and seed_summary(metrics, runs) or array({}),
    })
end

function scoring.evaluate(task, options)
    assert(type(task) == "table", "eval task must be a table")
    local formulation = task.formulation
    if formulation == "fg" then return scoring.generate(task, options) end
    if formulation == "cf" or formulation == "mcf" or formulation == "probability" then
        return scoring.loglikelihood(task, options)
    end
    error("unknown eval task formulation: " .. tostring(formulation), 0)
end

return scoring
