-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")
local tape = require("snowmoon.autograd.tape")
local transfer = require("snowmoon.ops.primitives.transfer")
local config = require("snowmoon.generation.config")
local runtime = require("snowmoon.generation.runtime")
local search = require("snowmoon.generation.search")
local beam = require("snowmoon.generation.beam")
local beam_constrained = require("snowmoon.generation.beam_constrained")
local beam_sampling = require("snowmoon.generation.beam_sampling")
local beam_group = require("snowmoon.generation.beam_group")
local speculative = require("snowmoon.generation.speculative")

local parse_config = config.parse_config
local expand_mask = runtime.expand_mask
local gather_rows = runtime.gather_rows
local make_context = runtime.make_context
local stream_end = runtime.stream_end
local stream_put = runtime.stream_put
local token_rows = runtime.token_rows
local run_search = search.run_search
local run_beam = beam.run_beam
local run_constrained_beam = beam_constrained.run_constrained_beam
local run_beam_sample = beam_sampling.run_beam_sample
local run_group_beam = beam_group.run_group_beam

local generation = {}

function generation.generate(forward, input_ids, options)
    capture.require_eager("generating tokens")
    replay.reject("generating tokens")
    assert(type(forward) == "function", "generation forward must be a function")
    local state = tensor.state(input_ids)
    assert(state ~= nil and #state.shape == 2 and state.shape[1] > 0 and state.shape[2] > 0,
        "generation input_ids must have shape {batch, time} with positive batch and time")
    assert(state.buffer.dtype == "int32" or state.buffer.dtype == "int64",
        "generation input_ids must be int32 or int64")
    input_ids = transfer.contiguous(input_ids)
    state = tensor.state(input_ids)
    local batch, prompt_length = state.shape[1], state.shape[2]
    local device = state.buffer.device
    local prompt_values = token_rows(input_ids)
    for b = 1, #prompt_values do
        local row = prompt_values[b]
        for index = 1, #row do
            local token = row[index]
            assert(type(token) == "number" and token >= 1 and token % 1 == 0 and token < 2^53,
                "generation input_ids must contain positive one-based token IDs")
        end
    end
    local config = parse_config(options, prompt_length, batch, device)
    config.token_dtype = state.buffer.dtype
    config.input_ids = input_ids
    return tape.no_grad(function()
        if config.streamer ~= nil then
            local prompt_context = make_context(0, prompt_length, 0, prompt_length, prompt_length,
                batch, batch, config.attention_mask, 1, config.num_return_sequences, device)
            stream_put(config, input_ids, prompt_context)
        end
        if config.budget == 0 then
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
            if config.streamer ~= nil then
                local mask = expand_mask(config, rows)
                local final_context = make_context(0, prompt_length, 0, prompt_length, prompt_length,
                    rows, batch, mask, 1, repeats, device)
                stream_end(config, final_context)
            end
            local result = { sequences = sequences }
            if config.output_scores then result.scores = {} end
            if config.num_beams > 1 then
                local scores = {}
                for index = 1, rows do scores[index] = 0 end
                result.sequences_scores = tensor.new(scores, { rows },
                    { dtype = "float32", device = device })
                if config.output_beam_indices then
                    result.beam_indices = tensor.new({}, { rows, 0 },
                        { dtype = "int64", device = device })
                end
            end
            return result
        end
        if config.constrained_beam then
            return run_constrained_beam(forward, input_ids, prompt_values, config)
        elseif config.group_beam then
            return run_group_beam(forward, input_ids, prompt_values, config)
        elseif config.num_beams > 1 then
            if config.beam_sampling then
                return run_beam_sample(forward, input_ids, prompt_values, config)
            end
            return run_beam(forward, input_ids, prompt_values, config)
        end
        if config.assistant_model ~= nil then
            return speculative.run_speculative(forward, config)
        end
        return run_search(forward, input_ids, prompt_values, config)
    end)
end

return generation
