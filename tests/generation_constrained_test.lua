-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"

local function num(value) return tonumber(value) end

local function rows(value)
    local raw = value:to_table()
    local result = {}
    for row = 1, #raw do
        local current = {}
        for column = 1, #raw[row] do current[column] = num(raw[row][column]) end
        result[row] = current
    end
    return result
end

local function flat(value)
    local result = {}
    for _, item in ipairs(value:to_table({ flat = true })) do result[#result + 1] = num(item) end
    return result
end

local function equal_rows(actual, expected, label)
    assert(#actual == #expected, label .. " row count")
    for row = 1, #expected do
        assert(#actual[row] == #expected[row],
            ("%s row %d length: expected %d, got %d"):format(label, row, #expected[row], #actual[row]))
        for column = 1, #expected[row] do
            assert(actual[row][column] == expected[row][column],
                ("%s [%d,%d]: expected %s, got %s"):format(label, row, column,
                    tostring(expected[row][column]), tostring(actual[row][column])))
        end
    end
end

local function prompt_tensor(values, dtype)
    local flat_values = {}
    for _, row in ipairs(values) do
        for _, value in ipairs(row) do flat_values[#flat_values + 1] = value end
    end
    return sm.indices(flat_values, { #values, #values[1] }, { dtype = dtype or "int64", device = device })
end

local function constant_forward(values, vocab)
    return function(ids)
        local shape = ids:shape()
        local output = {}
        for row = 1, shape[1] do
            for token = 1, vocab do output[(row - 1) * vocab + token] = values[token] end
        end
        return sm.tensor(output, { shape[1], vocab }, { dtype = "float32", device = device })
    end
end

local function contains_sequence(row, pattern)
    for start = 1, #row - #pattern + 1 do
        local matched = true
        for offset = 1, #pattern do
            if row[start + offset - 1] ~= pattern[offset] then matched = false break end
        end
        if matched then return true end
    end
    return false
end

local prompt = prompt_tensor({ { 1, 2 } })

-- bad_words_ids: unconditional bans, prefix bans, EOS handling, overrides ------
local ban_forward = constant_forward({ 0, 4, 3, 1 }, 4)
local banned = sm.generation.generate(ban_forward, prompt, {
    max_new_tokens = 2, bad_words_ids = { { 2 } }, output_scores = true,
})
equal_rows(rows(banned.sequences), { { 1, 2, 3, 3 } }, "unconditional bad word")
assert(banned.scores[1]:get(1, 2) == -math.huge and banned.scores[1]:get(1, 3) == 3)

local prefix_banned = sm.generation.generate(ban_forward, prompt, {
    max_new_tokens = 2, bad_words_ids = { { 1, 2, 2 } },
})
equal_rows(rows(prefix_banned.sequences), { { 1, 2, 3, 2 } }, "prefix-conditioned bad word")

local eos_model = constant_forward({ 0, 1, 1, 5 }, 4)
local eos_not_banned = sm.generation.generate(eos_model, prompt, {
    max_new_tokens = 2, eos_token_id = 4, bad_words_ids = { { 4 } },
})
equal_rows(rows(eos_not_banned.sequences), { { 1, 2, 4 } }, "single-token EOS bad word is ignored")
check.fails("finite maximum", function()
    sm.generation.generate(ban_forward, prompt,
        { max_new_tokens = 1, bad_words_ids = { { 1 }, { 2 }, { 3 }, { 4 } } })
end)
check.fails("finite maximum", function()
    sm.generation.generate(ban_forward, prompt,
        { max_new_tokens = 1, num_beams = 2, bad_words_ids = { { 1 }, { 2 }, { 3 }, { 4 } } })
end)
check.fails("finite maximum", function()
    sm.generation.generate(ban_forward, prompt, {
        max_new_tokens = 1, num_beams = 2, do_sample = true,
        source = sm.random.key(1), bad_words_ids = { { 1 }, { 2 }, { 3 }, { 4 } },
    })
end)
check.fails("finite maximum", function()
    sm.generation.generate(ban_forward, prompt, {
        max_new_tokens = 1, num_beams = 2, num_beam_groups = 2,
        bad_words_ids = { { 1 }, { 2 }, { 3 }, { 4 } },
    })
end)
local unbanned = sm.generation.generate(ban_forward, prompt,
    { max_new_tokens = 1, bad_words_ids = false })
equal_rows(rows(unbanned.sequences), { { 1, 2, 2 } }, "bad_words_ids=false disables")

-- forced_bos, forced_eos, forced_tokens and conflicts -------------------------
local forced_bos = sm.generation.generate(ban_forward, prompt,
    { max_new_tokens = 3, forced_bos_token_id = 3, output_scores = true })
equal_rows(rows(forced_bos.sequences), { { 1, 2, 3, 2, 2 } }, "forced BOS")
assert(forced_bos.scores[1]:get(1, 3) == 0 and forced_bos.scores[1]:get(1, 2) == -math.huge)

local forced_eos = sm.generation.generate(ban_forward, prompt,
    { max_new_tokens = 2, forced_eos_token_id = 4, output_scores = true })
equal_rows(rows(forced_eos.sequences), { { 1, 2, 2, 4 } }, "forced EOS at final step")
assert(forced_eos.scores[2]:get(1, 4) == 0 and forced_eos.scores[2]:get(1, 2) == -math.huge)
local forced_eos_multi = sm.generation.generate(ban_forward, prompt,
    { max_new_tokens = 1, forced_eos_token_id = { 3, 4 }, output_scores = true })
assert(forced_eos_multi.scores[1]:get(1, 3) == 0 and forced_eos_multi.scores[1]:get(1, 4) == 0)

local forced_map = sm.generation.generate(ban_forward, prompt, {
    max_new_tokens = 3, forced_tokens = { false, 1 },
})
equal_rows(rows(forced_map.sequences), { { 1, 2, 2, 1, 2 } }, "forced_tokens step map")
local forced_disabled = sm.generation.generate(ban_forward, prompt,
    { max_new_tokens = 1, forced_tokens = {} })
equal_rows(rows(forced_disabled.sequences), { { 1, 2, 2 } }, "empty forced_tokens")
check.fails("conflicts with forced_tokens at step 1", function()
    sm.generation.generate(ban_forward, prompt,
        { max_new_tokens = 2, forced_bos_token_id = 2, forced_tokens = { 3 } })
end)
check.fails("conflicts with forced_tokens at the final step", function()
    sm.generation.generate(ban_forward, prompt,
        { max_new_tokens = 2, forced_eos_token_id = 4, forced_tokens = { false, 3 } })
end)
check.fails("conflicts with forced_eos_token_id for a one-token budget", function()
    sm.generation.generate(ban_forward, prompt,
        { max_new_tokens = 1, forced_bos_token_id = 2, forced_eos_token_id = 4 })
end)
local compatible_single = sm.generation.generate(ban_forward, prompt,
    { max_new_tokens = 1, forced_bos_token_id = 4, forced_eos_token_id = 4 })
equal_rows(rows(compatible_single.sequences), { { 1, 2, 4 } }, "matching forced BOS/EOS on one-token budget")

-- Forced token processors run after bad-words/min-length/prefix constraints.
local forced_over_bad = sm.generation.generate(ban_forward, prompt,
    { max_new_tokens = 1, forced_bos_token_id = 3, bad_words_ids = { { 3 } } })
equal_rows(rows(forced_over_bad.sequences), { { 1, 2, 3 } }, "forced BOS overrides bad words")
local forced_over_min = sm.generation.generate(eos_model, prompt,
    { max_new_tokens = 2, eos_token_id = 4, min_new_tokens = 2, forced_eos_token_id = 4 })
equal_rows(rows(forced_over_min.sequences), { { 1, 2, 2, 4 } }, "forced EOS overrides min_new_tokens")
local forced_over_prefix = sm.generation.generate(ban_forward, prompt, {
    max_new_tokens = 1, forced_bos_token_id = 3,
    prefix_allowed_tokens_fn = function() return { 1 } end,
})
equal_rows(rows(forced_over_prefix.sequences), { { 1, 2, 3 } }, "forced BOS overrides prefix mask")
-- Custom processors still run after forced processors.
local custom_override = sm.generation.generate(ban_forward, prompt, {
    max_new_tokens = 1, forced_bos_token_id = 3,
    logits_processor = function(ids, logits)
        local values = logits:to_table()
        local output = {}
        for row = 1, #values do
            for token = 1, #values[row] do output[#output + 1] = token == 2 and 10 or -math.huge end
        end
        return sm.tensor(output, logits:shape(), { dtype = "float32", device = device })
    end,
})
equal_rows(rows(custom_override.sequences), { { 1, 2, 2 } }, "custom processor runs after forced BOS")

-- prefix_allowed_tokens_fn callbacks and context ------------------------------
local prefix_calls = {}
local prefix_out = sm.generation.generate(ban_forward, prompt, {
    max_new_tokens = 3, output_scores = true,
    prefix_allowed_tokens_fn = function(batch_id, ids, context)
        local token_list = flat(ids)
        prefix_calls[#prefix_calls + 1] = {
            batch_id = batch_id, tokens = token_list, step = context.step,
            rows = context.rows, dtype = ids:dtype(), device = ids:device(),
        }
        if #token_list == 2 then return { 3 } end
        return { token_list[#token_list] == 3 and 1 or 3 }
    end,
})
assert(#prefix_calls == 3)
assert(prefix_calls[1].batch_id == 1 and prefix_calls[1].step == 1
    and prefix_calls[1].rows == 1 and prefix_calls[1].dtype == "int64"
    and prefix_calls[1].device == device)
equal_rows({ prefix_calls[1].tokens }, { { 1, 2 } }, "prefix callback receives 1D token tensor")
equal_rows({ prefix_calls[2].tokens }, { { 1, 2, 3 } }, "prefix callback sees generated token")
equal_rows(rows(prefix_out.sequences), { { 1, 2, 3, 1, 3 } }, "prefix callback sequence")
assert(prefix_out.scores[1]:get(1, 3) == 3 and prefix_out.scores[1]:get(1, 2) == -math.huge)

local empty_prefix = check.fails
empty_prefix("returned no allowed tokens for batch 1", function()
    sm.generation.generate(ban_forward, prompt, {
        max_new_tokens = 1, prefix_allowed_tokens_fn = function() return {} end,
    })
end)
check.fails("prefix_allowed_tokens_fn result must be a dense array", function()
    sm.generation.generate(ban_forward, prompt,
        { max_new_tokens = 1, prefix_allowed_tokens_fn = function() return nil end })
end)
check.fails("prefix_allowed_tokens_fn token must be an integer", function()
    sm.generation.generate(ban_forward, prompt,
        { max_new_tokens = 1, prefix_allowed_tokens_fn = function() return { 0 } end })
end)
check.fails("prefix_allowed_tokens_fn token exceeds vocabulary size", function()
    sm.generation.generate(ban_forward, prompt,
        { max_new_tokens = 1, prefix_allowed_tokens_fn = function() return { 5 } end })
end)
check.fails("finite maximum", function()
    sm.generation.generate(ban_forward, prompt, {
        max_new_tokens = 1, bad_words_ids = { { 3 } },
        prefix_allowed_tokens_fn = function() return { 3 } end,
    })
end)
local prefix_off = sm.generation.generate(ban_forward, prompt,
    { max_new_tokens = 1, prefix_allowed_tokens_fn = false })
equal_rows(rows(prefix_off.sequences), { { 1, 2, 2 } }, "prefix_allowed_tokens_fn=false disables")

-- Sampling repeats rows but reports the original one-based batch id per row.
local sampling_batches = {}
local sampling_prefix = sm.generation.generate(ban_forward, prompt_tensor({ { 1, 2 }, { 3, 1 } }), {
    max_new_tokens = 2, num_return_sequences = 2, do_sample = true,
    source = sm.random.generator(77), prefix_allowed_tokens_fn = function(batch_id, ids, context)
        sampling_batches[#sampling_batches + 1] = { batch_id = batch_id, rows = context.rows,
            returns = context.num_return_sequences, time = ids:shape()[1] }
        return { batch_id == 1 and 3 or 4 }
    end,
})
assert(#sampling_batches == 8)
for step = 1, 2 do
    local offset = (step - 1) * 4
    assert(sampling_batches[offset + 1].batch_id == 1 and sampling_batches[offset + 2].batch_id == 1)
    assert(sampling_batches[offset + 3].batch_id == 2 and sampling_batches[offset + 4].batch_id == 2)
    for index = 1, 4 do
        assert(sampling_batches[offset + index].rows == 4
            and sampling_batches[offset + index].returns == 2)
    end
end
for row_index, generated in ipairs(rows(sampling_prefix.sequences)) do
    local expected_token = row_index <= 2 and 3 or 4
    assert(generated[3] == expected_token and generated[4] == expected_token,
        "sampling prefix mask did not constrain row " .. row_index)
end

-- Beam and beam-sampling prefix masks use beam rows and original batch IDs.
local beam_prefix_calls = {}
local beam_prefix = sm.generation.generate(ban_forward, prompt_tensor({ { 1, 2 }, { 3, 1 } }), {
    max_new_tokens = 2, num_beams = 2, num_return_sequences = 2,
    prefix_allowed_tokens_fn = function(batch_id, ids, context)
        beam_prefix_calls[#beam_prefix_calls + 1] = batch_id
        assert(context.rows == 4 and context.num_beams == 2 and context.num_return_sequences == 2)
        return { batch_id == 1 and 3 or 1 }
    end,
})
equal_rows(rows(beam_prefix.sequences), {
    { 1, 2, 3, 3 }, { 1, 2, 3, 3 }, { 3, 1, 1, 1 }, { 3, 1, 1, 1 },
}, "beam prefix masks")
assert(#beam_prefix_calls == 8)

local beam_sample_prefix_calls = {}
local beam_sample_prefix = sm.generation.generate(ban_forward, prompt_tensor({ { 1, 2 }, { 3, 1 } }), {
    max_new_tokens = 2, num_beams = 2, num_return_sequences = 2, do_sample = true,
    source = sm.random.key(909), prefix_allowed_tokens_fn = function(batch_id, ids, context)
        beam_sample_prefix_calls[#beam_sample_prefix_calls + 1] = batch_id
        assert(context.rows == 4 and context.num_beams == 2)
        return { batch_id == 1 and 3 or 1 }
    end,
})
assert(#beam_sample_prefix_calls == 8)
for row_index, generated in ipairs(rows(beam_sample_prefix.sequences)) do
    local expected_token = row_index <= 2 and 3 or 1
    assert(generated[3] == expected_token and generated[4] == expected_token)
end

-- Group beam logits processors see group-local rows and beam_group.
local group_prefix_calls = {}
local group_prefix = sm.generation.generate(ban_forward, prompt_tensor({ { 1, 2 }, { 3, 1 } }), {
    max_new_tokens = 2, num_beams = 4, num_beam_groups = 2, num_return_sequences = 2,
    prefix_allowed_tokens_fn = function(batch_id, ids, context)
        group_prefix_calls[#group_prefix_calls + 1] = {
            batch_id = batch_id, rows = context.rows, group = context.beam_group,
            groups = context.num_beam_groups, time = ids:shape()[1],
        }
        return { batch_id == 1 and 3 or 1 }
    end,
})
equal_rows(rows(group_prefix.sequences), {
    { 1, 2, 3, 3 }, { 1, 2, 3, 3 }, { 3, 1, 1, 1 }, { 3, 1, 1, 1 },
}, "group beam prefix masks")
assert(#group_prefix_calls == 16)
for step = 1, 2 do
    for group = 1, 2 do
        local base = (step - 1) * 8 + (group - 1) * 4
        for row = 1, 4 do
            local call = group_prefix_calls[base + row]
            assert(call.group == group and call.groups == 2 and call.rows == 4)
            assert(call.batch_id == (row <= 2 and 1 or 2))
            assert(call.time == step + 1)
        end
    end
end

-- Frequency and presence penalties apply to generated tokens only ------------
local weighted_prompt = prompt_tensor({ { 1, 2 } })
local weighted = sm.generation.generate(constant_forward({ 0, 4, 3, 0 }, 4), weighted_prompt, {
    max_new_tokens = 3, frequency_penalty = 1, presence_penalty = 0, output_scores = true,
})
equal_rows(rows(weighted.sequences), { { 1, 2, 2, 2, 3 } }, "frequency penalty sequence")
assert(weighted.scores[1]:get(1, 2) == 4, "prompt tokens are not counted by frequency penalty")
assert(math.abs(weighted.scores[3]:get(1, 2) - 2) < 1e-6, "frequency penalty scales with token count")
assert(math.abs(weighted.scores[3]:get(1, 3) - 3) < 1e-6)

local presence = sm.generation.generate(constant_forward({ 0, 4, 3, 0 }, 4), weighted_prompt, {
    max_new_tokens = 3, frequency_penalty = 0, presence_penalty = 1, output_scores = true,
})
assert(presence.scores[1]:get(1, 2) == 4, "prompt tokens are not counted by presence penalty")
assert(math.abs(presence.scores[2]:get(1, 2) - 3) < 1e-6)
assert(math.abs(presence.scores[3]:get(1, 2) - 3) < 1e-6, "presence penalty applies once")
local negative = sm.generation.generate(constant_forward({ 0, 4, 3, 0 }, 4), weighted_prompt, {
    max_new_tokens = 2, frequency_penalty = -1, presence_penalty = -1, output_scores = true,
})
assert(math.abs(negative.scores[2]:get(1, 2) - 6) < 1e-6, "negative penalties reward repetition")

-- Constrained beam search force_words_ids ------------------------------------
local constrained_forward = constant_forward({ 0, 4, 3, 1 }, 4)
local constrained_phrase = sm.generation.generate(constrained_forward, prompt, {
    max_new_tokens = 2, num_beams = 2, num_return_sequences = 1,
    force_words_ids = { { 3, 1 } },
})
equal_rows(rows(constrained_phrase.sequences), { { 1, 2, 3, 1 } }, "constrained phrase")
local constrained_multiple = sm.generation.generate(constrained_forward, prompt_tensor({ { 2, 2 } }), {
    max_new_tokens = 2, num_beams = 3, num_return_sequences = 1,
    force_words_ids = { { 3 }, { 1 } },
})
equal_rows(rows(constrained_multiple.sequences), { { 2, 2, 3, 1 } }, "multiple phrasal constraints")
local constrained_disjunctive = sm.generation.generate(constrained_forward, prompt, {
    max_new_tokens = 2, num_beams = 2, num_return_sequences = 1,
    force_words_ids = { { { 3, 1 }, { 4, 4 } } },
})
local disjunctive_rows = rows(constrained_disjunctive.sequences)
assert(contains_sequence(disjunctive_rows[1], { 3, 1 })
    or contains_sequence(disjunctive_rows[1], { 4, 4 }), "disjunctive constraint not satisfied")

local unconstrained_reference = sm.generation.generate(constrained_forward, prompt, {
    max_new_tokens = 3, num_beams = 2, num_return_sequences = 2,
})
local prompt_satisfied = sm.generation.generate(constrained_forward, prompt, {
    max_new_tokens = 3, num_beams = 2, num_return_sequences = 2, force_words_ids = { { 1, 2 } },
})
equal_rows(rows(prompt_satisfied.sequences), rows(unconstrained_reference.sequences),
    "constraint already satisfied by prompt")

local impossible = sm.generation.generate(constrained_forward, prompt, {
    max_new_tokens = 1, num_beams = 2, num_return_sequences = 1, force_words_ids = { { 3, 1 } },
})
equal_rows(rows(impossible.sequences), { { 1, 2, 2 } }, "unsatisfiable constraint fallback")
local impossible_blocked = sm.generation.generate(constrained_forward, prompt, {
    max_new_tokens = 2, num_beams = 2, num_return_sequences = 1,
    force_words_ids = { { 3, 1 } }, bad_words_ids = { { 3 }, { 1 } },
})
assert(#rows(impossible_blocked.sequences) == 1)

check.fails("force_words_ids must not be an empty array", function()
    sm.generation.generate(constrained_forward, prompt,
        { max_new_tokens = 1, num_beams = 2, force_words_ids = {} })
end)
check.fails("must not be empty", function()
    sm.generation.generate(constrained_forward, prompt,
        { max_new_tokens = 1, num_beams = 2, force_words_ids = { {} } })
end)
check.fails("entries must be positive exact integers", function()
    sm.generation.generate(constrained_forward, prompt,
        { max_new_tokens = 1, num_beams = 2, force_words_ids = { { 0 } } })
end)
check.fails("complete subsets of another alternative", function()
    sm.generation.generate(constrained_forward, prompt,
        { max_new_tokens = 1, num_beams = 2, force_words_ids = { { { 3 }, { 3, 1 } } } })
end)
check.fails("requires num_beams > 1", function()
    sm.generation.generate(constrained_forward, prompt,
        { max_new_tokens = 1, force_words_ids = { { 3 } } })
end)
check.fails("requires do_sample=false", function()
    sm.generation.generate(constrained_forward, prompt, {
        max_new_tokens = 1, num_beams = 2, do_sample = true, source = sm.random.key(1),
        force_words_ids = { { 3 } },
    })
end)
check.fails("does not support num_beam_groups > 1", function()
    sm.generation.generate(constrained_forward, prompt, {
        max_new_tokens = 1, num_beams = 2, num_beam_groups = 2, force_words_ids = { { 3 } },
    })
end)
check.fails("force_words_ids token exceeds vocabulary size", function()
    sm.generation.generate(constrained_forward, prompt,
        { max_new_tokens = 1, num_beams = 2, force_words_ids = { { 9 } } })
end)
local disabled_force = sm.generation.generate(constrained_forward, prompt,
    { max_new_tokens = 1, force_words_ids = false })
equal_rows(rows(disabled_force.sequences), { { 1, 2, 2 } }, "force_words_ids=false disables")

-- Validation for new options -------------------------------------------------
check.fails("generation bad_words_ids must not be an empty array", function()
    sm.generation.generate(ban_forward, prompt, { max_new_tokens = 1, bad_words_ids = {} })
end)
check.fails("bad_words_ids entries must not be empty", function()
    sm.generation.generate(ban_forward, prompt, { max_new_tokens = 1, bad_words_ids = { {} } })
end)
check.fails("generation bad_words_ids token must be an integer", function()
    sm.generation.generate(ban_forward, prompt, { max_new_tokens = 1, bad_words_ids = { { 0 } } })
end)
check.fails("generation bad_words_ids token must be an integer", function()
    sm.generation.generate(ban_forward, prompt, { max_new_tokens = 1, bad_words_ids = { { 1.5 } } })
end)
check.fails("bad_words_ids token exceeds vocabulary size", function()
    sm.generation.generate(ban_forward, prompt, { max_new_tokens = 1, bad_words_ids = { { 5 } } })
end)
check.fails("generation forced_bos_token_id must be an integer", function()
    sm.generation.generate(ban_forward, prompt, { max_new_tokens = 1, forced_bos_token_id = 0 })
end)
check.fails("generation forced_eos_token_id must be", function()
    sm.generation.generate(ban_forward, prompt, { max_new_tokens = 1, forced_eos_token_id = "x" })
end)
check.fails("forced_tokens token must be an integer", function()
    sm.generation.generate(ban_forward, prompt, { max_new_tokens = 1, forced_tokens = { 1.5 } })
end)
check.fails("generation forced_bos_token_id exceeds vocabulary size", function()
    sm.generation.generate(ban_forward, prompt, { max_new_tokens = 1, forced_bos_token_id = 5 })
end)
check.fails("generation forced_eos_token_id exceeds vocabulary size", function()
    sm.generation.generate(ban_forward, prompt, { max_new_tokens = 1, forced_eos_token_id = 5 })
end)
check.fails("generation forced_tokens token exceeds vocabulary size", function()
    sm.generation.generate(ban_forward, prompt, { max_new_tokens = 1, forced_tokens = { 5 } })
end)
check.fails("generation prefix_allowed_tokens_fn must be a function", function()
    sm.generation.generate(ban_forward, prompt, { max_new_tokens = 1, prefix_allowed_tokens_fn = 5 })
end)
check.fails("generation frequency_penalty must be in [-2, 2]", function()
    sm.generation.generate(ban_forward, prompt, { max_new_tokens = 1, frequency_penalty = 2.5 })
end)
check.fails("generation frequency_penalty must be in [-2, 2]", function()
    sm.generation.generate(ban_forward, prompt, { max_new_tokens = 1, frequency_penalty = -2.5 })
end)
check.fails("generation presence_penalty must be in [-2, 2]", function()
    sm.generation.generate(ban_forward, prompt, { max_new_tokens = 1, presence_penalty = 3 })
end)
check.fails("generation presence_penalty must be finite", function()
    sm.generation.generate(ban_forward, prompt, { max_new_tokens = 1, presence_penalty = 0 / 0 })
end)

print("PASS " .. device .. " constrained generation: bad words, forced tokens, prefix callbacks, weighted penalties, and constrained beam search")
