-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local files = require("snowmoon.core.checkpoint_file")
local codec = require("snowmoon.checkpoint.codec")
local components = require("snowmoon.checkpoint.components")
local gpt2 = require("examples.gpt2.gpt2_model")
local train = require("examples.gpt2.train")

local contract = {}
local batch_size, context, seed, lr = 2, 32, 9137, 0.001
local restart_step, final_step = 3, 8

local function read(path)
    return files.with_file(path, "rb", function(file) return assert(file:read("*a")) end)
end

local function same_weights(expected, actual, message)
    local actual_weights = actual:state_view()
    for name, value in pairs(expected:state_view()) do
        local other = assert(actual_weights[name], message .. ": " .. name)
        assert(value:eq(other):all():get(), message .. ": " .. name)
    end
end

local function inspect_trace(path, first, last, token_count)
    local content = read(path)
    local step, loss = first, nil
    for line in content:gmatch("([^\n]*)\n") do
        local update, first_start, second_start, raw_loss = line:match("^update=(%d+) batch_starts=(%d+),(%d+) loss=(%S+)$")
        assert(tonumber(update) == step and step <= last, "unexpected GPT-2 replay update: " .. path)
        local expected = train.batch_starts(token_count, context, batch_size, seed, step)
        assert(tonumber(first_start) == expected[1] and tonumber(second_start) == expected[2],
            "GPT-2 replay window differs from the pinned sampler at update " .. step)
        loss = tonumber(raw_loss)
        assert(loss and loss >= 0 and loss < math.huge, "invalid GPT-2 replay loss at update " .. step)
        step = step + 1
    end
    assert(step == last + 1 and content:sub(-1) == "\n", "incomplete GPT-2 replay trace: " .. path)
    return content, loss
end

local function inspect_log(path, trace, step, loss)
    local raw = read(path)
    local updates, final = {}, nil
    for line in raw:gmatch("([^\n]*)\n") do
        if line:match("^update=") then updates[#updates + 1] = line .. "\n" end
        if line:match("^step=") then
            assert(final == nil, "repeated GPT-2 replay final line: " .. path)
            final = line .. "\n"
        end
    end
    assert(table.concat(updates) == trace and final == ("step=%d loss=%.8f\n"):format(step, loss)
        and raw:sub(-#final) == final, "GPT-2 replay log differs from its trace: " .. path)
    return final
end

local function inspect_checkpoint(path, model, optimizer, expected, step, loss)
    local saved = files.with_file(path, "rb", codec.read)
    local state = saved.training
    assert(type(state) == "table" and state.step == step, "GPT-2 replay checkpoint step differs: " .. path)
    assert(state.last_loss == loss, "GPT-2 replay checkpoint loss differs: " .. path)
    assert(state.model_identity == expected.model and state.tokenizer_identity == expected.tokenizer
        and state.data_identity == expected.data and state.data_tokens == expected.tokens,
        "GPT-2 replay checkpoint input identity differs: " .. path)
    assert(state.precision == "float32" and state.sampler_version == 2 and state.context == context
        and state.batch_size == batch_size and state.seed == seed and state.lr == lr,
        "GPT-2 replay checkpoint settings differ: " .. path)
    local training = {
        state_dict = function() return {} end,
        prepare_load_state_dict = function() return function() end end,
    }
    components.restore({ model = model, optimizer = optimizer, training = training }, saved)
    for name, moment in pairs(saved.optimizer.states) do
        assert(moment and moment.step == step, "GPT-2 replay optimizer step differs: " .. name)
        assert(moment.first:isfinite():all():get() and moment.second:isfinite():all():get(),
            "GPT-2 replay optimizer has non-finite moments: " .. name)
    end
    for name, value in pairs(model:state_view()) do
        assert(value:isfinite():all():get(), "GPT-2 replay checkpoint has non-finite weights: " .. name)
    end
end

function contract.validate(artifact, corpus_path, tokenizer_dir, recipe)
    local function model_at(name)
        local config = artifact(name .. "/config.json")
        artifact(name .. "/model.safetensors")
        local folder = assert(config:match("^(.*)/[^/]+$"))
        return gpt2.from_pretrained(folder, { device = "cpu", weights = "model.safetensors" })
    end
    local initial = model_at("initial")
    local expected_model = gpt2.new(gpt2.config_from_hf(recipe), "cpu")
    local config = initial.config
    assert(context == config.context and config.dtype == "float32"
        and sm.json.encode(config) == sm.json.encode(expected_model.config), "GPT-2 replay initial config differs from the archived fixture")
    same_weights(expected_model, initial, "GPT-2 replay initial weights differ from the archived fixture")

    local tokenizer = sm.tokenizer.from_pretrained(tokenizer_dir)
    local text = read(corpus_path)
    local tokens = tokenizer:encode(text)
    assert(#tokens > 1000, "GPT-2 replay corpus is shorter than the release workload")
    local model_id, tokenizer_id, data_id = train.fingerprints(config, tokenizer, text, tokens)
    local identity = { model = model_id, tokenizer = tokenizer_id, data = data_id, tokens = #tokens }
    local full, full_loss = inspect_trace(artifact("full.updates"), 1, final_step, #tokens)
    assert(full == read(artifact("replayed.updates")), "GPT-2 replayed trace differs from the full trace")
    local partial, partial_loss = inspect_trace(artifact("partial.updates"), 1, restart_step, #tokens)
    local resumed, resumed_loss = inspect_trace(artifact("resumed.updates"), restart_step + 1, final_step, #tokens)
    assert(partial .. resumed == full and resumed_loss == full_loss, "GPT-2 replay traces differ at the restart boundary")
    local final = inspect_log(artifact("full.log"), full, final_step, full_loss)
    inspect_log(artifact("partial.log"), partial, restart_step, partial_loss)
    inspect_log(artifact("resumed.log"), resumed, final_step, resumed_loss)
    assert(read(artifact("full-final.log")) == final and read(artifact("resumed-final.log")) == final,
        "GPT-2 replay terminal records disagree")

    local optimizer = sm.optim.AdamW(initial:parameters(), { lr = lr })
    inspect_checkpoint(artifact("partial.chk"), initial, optimizer, identity, restart_step, partial_loss)
    inspect_checkpoint(artifact("full.chk"), initial, optimizer, identity, final_step, full_loss)
    local exported = model_at("full")
    assert(sm.json.encode(exported.config) == sm.json.encode(config), "GPT-2 replay exported config differs")
    same_weights(initial, exported, "GPT-2 replay export differs from the final checkpoint")
    return identity
end

return contract
