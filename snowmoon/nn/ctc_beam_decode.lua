-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local ctc_shape = require("snowmoon.ops.ctc_shape")
local tensor = require("snowmoon.core.tensor")

local neg_inf = -math.huge

local function logadd(left, right)
    if left == neg_inf then return right end
    if right == neg_inf then return left end
    local maximum = math.max(left, right)
    return maximum + math.log(math.exp(left - maximum) + math.exp(right - maximum))
end

local function key_of(prefix)
    return table.concat(prefix, ",")
end

local function add_state(states, prefix, key, blank_probability, nonblank_probability)
    local state = states[key]
    if state == nil then
        state = { prefix = prefix, pb = neg_inf, pnb = neg_inf }
        states[key] = state
    end
    if blank_probability ~= nil and blank_probability ~= neg_inf then
        state.pb = logadd(state.pb, blank_probability)
    end
    if nonblank_probability ~= nil and nonblank_probability ~= neg_inf then
        state.pnb = logadd(state.pnb, nonblank_probability)
    end
    return state
end

local function beam_search(frames, classes, blank, beam_size, state, strides, batch)
    if frames == 0 then return {} end
    local beams = { [""] = { prefix = {}, pb = neg_inf, pnb = 0 } }
    local offset = state.offset + (batch - 1) * strides[1]
    for frame = 0, frames - 1 do
        local base = offset + frame * strides[2]
        local logits_frame = {}
        local maximum = neg_inf
        for class = 1, classes do
            local value = state.buffer.data[base + (class - 1) * strides[3]]
            assert(value == value and math.abs(value) < math.huge, "CTC beam decoding requires finite logits")
            logits_frame[class] = value
            if value > maximum then maximum = value end
        end
        local total = 0
        for class = 1, classes do total = total + math.exp(logits_frame[class] - maximum) end
        local normalizer = maximum + math.log(total)
        local logprobs = {}
        for class = 1, classes do logprobs[class] = logits_frame[class] - normalizer end
        local next_states = {}
        for _, beam in pairs(beams) do
            local prefix = beam.prefix
            local key = key_of(prefix)
            local consider = logadd(beam.pb, beam.pnb)
            for class = 1, classes do
                local lp = logprobs[class]
                if class == blank then
                    add_state(next_states, prefix, key, consider + lp, nil)
                else
                    local last = #prefix > 0 and prefix[#prefix] or nil
                    if last == class then
                        add_state(next_states, prefix, key, nil, beam.pnb + lp)
                        local extended = {}
                        for index = 1, #prefix do extended[index] = prefix[index] end
                        extended[#extended + 1] = class
                        add_state(next_states, extended, key_of(extended), nil, beam.pb + lp)
                    else
                        local extended = {}
                        for index = 1, #prefix do extended[index] = prefix[index] end
                        extended[#extended + 1] = class
                        add_state(next_states, extended, key_of(extended), nil, consider + lp)
                    end
                end
            end
        end
        local ordered = {}
        for key, candidate in pairs(next_states) do
            candidate.key = key
            candidate.score = logadd(candidate.pb, candidate.pnb)
            ordered[#ordered + 1] = candidate
        end
        table.sort(ordered, function(left, right)
            if left.score == right.score then return left.key < right.key end
            return left.score > right.score
        end)
        beams = {}
        for index = 1, math.min(beam_size, #ordered) do
            local candidate = ordered[index]
            beams[candidate.key] = candidate
        end
    end
    local ordered = {}
    for key, beam in pairs(beams) do
        beam.key = key
        beam.score = logadd(beam.pb, beam.pnb)
        ordered[#ordered + 1] = beam
    end
    table.sort(ordered, function(left, right)
        if left.score == right.score then return left.key < right.key end
        return left.score > right.score
    end)
    local result = {}
    for index = 1, #ordered[1].prefix do result[index] = ordered[1].prefix[index] end
    return result
end

return function(logits, lengths, blank, options)
    capture.require_eager("CTC beam decoding reads tensor values")
    assert(options == nil or type(options) == "table", "CTC beam decode options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "beam_size", "unknown CTC beam decode option: " .. tostring(key))
    end
    local beam_size = options.beam_size == nil and 5 or options.beam_size
    assert(type(beam_size) == "number" and beam_size >= 1 and beam_size < 2^53 and beam_size % 1 == 0,
        "CTC beam_size must be a positive exact integer")
    local state = tensor.state(logits)
    local plan = ctc_shape(state, lengths, blank)
    if state.buffer.device ~= "cpu" then state = tensor.state(logits:to("cpu")) end
    local sequences = {}
    for batch, frames in ipairs(plan.frames) do
        sequences[batch] = beam_search(frames, plan.classes, plan.blank, beam_size,
            state, state.strides, batch)
    end
    return sequences
end
