-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local fingerprint = require("examples.data_fingerprint")

local choices = { " apple", " orange", " banana", " grape" }
local evaluation = {
    { stem = "The girl found the", erase = "The girl looked all around.", query = " The girl found the",
        filler = " The wind blew through the trees. It was quiet outside." },
    { stem = "The boy packed the", erase = "The boy was done packing.", query = " The boy packed the",
        filler = " The sun came out. Birds sang by the stream." },
}
local training = {
    { stem = "Ben saw the", query = " Ben saw the", filler = " Clouds moved across a bright sky." },
    { stem = "Mia liked the", query = " Mia liked the", filler = " A small dog ran around the yard." },
    { stem = "Lily drew the", query = " Lily drew the", filler = " There was a warm light in the room." },
    { stem = "Tom took the", query = " Tom took the", filler = " Some people walked slowly down the road." },
}
local extended_evaluation = {
    { stem = "The farmer picked the", erase = "The farmer stood there quietly.",
        query = " The farmer picked the",
        filler = " A gentle breeze crossed the open field and moved the tall grass." },
    { stem = "The child chose the", erase = "The child ran outside there.",
        query = " The child chose the",
        filler = " A small bird landed on the fence and looked around the garden." },
    { stem = "The visitor requested the", erase = "The visitor waited there calmly.",
        query = " The visitor requested the",
        filler = " The old clock ticked softly in the hall while sunlight filled the room." },
    { stem = "The chef sliced the", erase = "The chef worked quickly there.",
        query = " The chef sliced the",
        filler = " Steam rose from a pot near the window as evening settled over town." },
}
local extended_training = {
    { stem = "Sam found the", query = " Sam found the", filler = " A blue ribbon lay beside the wooden gate." },
    { stem = "Nora drew the", query = " Nora drew the", filler = " The chalk squeaked across a clean board." },
    { stem = "Dad bought the", query = " Dad bought the", filler = " A paper bag rested on the kitchen table." },
    { stem = "Ana chose the", query = " Ana chose the", filler = " The morning air felt cool and fresh outside." },
}
local workload = { lengths = { 24, 64, 128, 320 }, batch_size = 2 }
local suites = {
    default = { training = training, evaluation = evaluation },
    extended = {
        training = (function()
            local values = {}
            for _, item in ipairs(training) do values[#values + 1] = item end
            for _, item in ipairs(extended_training) do values[#values + 1] = item end
            return values
        end)(),
        evaluation = (function()
            local values = {}
            for _, item in ipairs(evaluation) do values[#values + 1] = item end
            for _, item in ipairs(extended_evaluation) do values[#values + 1] = item end
            return values
        end)(),
    },
}

local function encode_cases(tokenizer, cases, ids)
    local encoded = {}
    for index, case in ipairs(cases) do
        local query, filler = tokenizer:encode(case.query), tokenizer:encode(case.filler)
        local erased = case.erase and tokenizer:encode(case.erase)
        local facts = {}
        for choice, answer in ipairs(choices) do
            local fact = tokenizer:encode(case.stem .. answer .. ".")
            assert(fact[#fact - 1] == ids[choice], "fact tokens do not contain the expected choice before punctuation")
            assert(not erased or #fact == #erased, "erasing the fact changed its token length")
            facts[choice] = fact
        end
        local has_answer = {}
        for _, id in ipairs(ids) do has_answer[id] = true end
        for _, sequence in ipairs({ query, filler, erased }) do
            for _, token in ipairs(sequence) do
                assert(not has_answer[token], "query, filler, or erased fact gives away an answer")
            end
        end
        encoded[index] = { query = query, filler = filler, erased = erased, facts = facts }
    end
    return encoded
end

function workload.prepare(tokenizer, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "retrieval workload options must be a table")
    for key in pairs(options) do assert(key == "suite", "unknown retrieval workload option: " .. tostring(key)) end
    local suite = options.suite == nil and "default" or options.suite
    assert(suites[suite] ~= nil, "retrieval suite must be 'default' or 'extended'")
    local selected = suites[suite]
    local ids, used = {}, {}
    for index, choice in ipairs(choices) do
        local encoded = tokenizer:encode(choice)
        assert(#encoded == 1 and not used[encoded[1]], "retrieval choices must be distinct single tokens")
        ids[index], used[encoded[1]] = encoded[1], true
    end
    local train, held_out = encode_cases(tokenizer, selected.training, ids),
        encode_cases(tokenizer, selected.evaluation, ids)
    local train_facts, train_queries = {}, {}
    for _, case in ipairs(train) do
        train_queries[table.concat(case.query, ",")] = true
        for _, fact in ipairs(case.facts) do train_facts[table.concat(fact, ",")] = true end
    end
    for _, case in ipairs(held_out) do
        assert(not train_queries[table.concat(case.query, ",")], "held-out retrieval query appears in training")
        for _, fact in ipairs(case.facts) do
            assert(not train_facts[table.concat(fact, ",")], "held-out retrieval fact appears in training")
        end
    end
    return { ids = ids, train = train, held_out = held_out, suite = suite,
        identity = fingerprint(sm.json.encode({ train = train, held_out = held_out, choices = ids })) }
end

local function append_prompt(values, case, fact, length, rotation)
    local remaining = length - #fact - #case.query
    assert(remaining >= 0 and #case.filler > 0, "retrieval prompt does not fit the context")
    for _, token in ipairs(fact) do values[#values + 1] = token end
    for index = 1, remaining do
        values[#values + 1] = case.filler[(rotation + index - 1) % #case.filler + 1]
    end
    for _, token in ipairs(case.query) do values[#values + 1] = token end
end

function workload.training_batch(data, device, length, seed, update)
    local values, targets, selection = {}, {}, {}
    local count = #data.train * #data.ids
    for row = 1, workload.batch_size do
        local example = ((workload.batch_size * (update - 1) + row - 1) * 5 + seed) % count
        local case = data.train[math.floor(example / #data.ids) + 1]
        local choice = example % #data.ids + 1
        append_prompt(values, case, case.facts[choice], length, update + seed)
        targets[row], selection[row] = data.ids[choice], example + 1
    end
    return sm.indices(values, { workload.batch_size, length }, { device = device }),
        sm.indices(targets, { workload.batch_size }, { device = device }), table.concat(selection, ",")
end

local function scores(model, device, case, fact, length, ids)
    local prompt = {}
    append_prompt(prompt, case, fact, length, 0)
    local input = sm.indices(prompt, { 1, length }, { device = device })
    local output = model(input, { last_logits_only = true }):select(1, 1):select(1, 1):to("cpu")
    local values, best = {}, 1
    for index, id in ipairs(ids) do
        local value = output:get(id)
        assert(value == value and math.abs(value) < math.huge, "nonfinite retrieval logit")
        values[index] = value
        if value > values[best] then best = index end
    end
    local total = 0
    for _, value in ipairs(values) do total = total + math.exp(value - values[best]) end
    local normalizer = values[best] + math.log(total)
    for index, value in ipairs(values) do values[index] = value - normalizer end
    return values, best
end

function workload.evaluate(model, data, device, lengths)
    return sm.no_grad(function()
        local results = {}
        for _, length in ipairs(lengths) do
            local count, correct, erased_correct, gain = 0, 0, 0, 0
            local loss, erased_loss = 0, 0
            for _, case in ipairs(data.held_out) do
                local erased_values, erased_best = scores(model, device, case, case.erased, length, data.ids)
                for index, fact in ipairs(case.facts) do
                    local values, best = scores(model, device, case, fact, length, data.ids)
                    count = count + 1
                    if best == index then correct = correct + 1 end
                    if erased_best == index then erased_correct = erased_correct + 1 end
                    loss, erased_loss = loss - values[index], erased_loss - erased_values[index]
                    gain = gain + values[index] - erased_values[index]
                end
            end
            results[#results + 1] = { context = length, local_window = model.config.window_size, trials = count,
                correct = correct, erased_correct = erased_correct, mean_correct_logprob_gain = gain / count,
                loss = loss / count, erased_loss = erased_loss / count }
        end
        return results
    end)
end

return workload
