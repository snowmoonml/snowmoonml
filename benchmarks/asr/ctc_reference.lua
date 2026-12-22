-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local tensor = require("snowmoon.core.tensor")

-- Probability-space forward/backward with a per-frame normalizer. The
-- production implementation uses a log-space trellis.
return function(logits, targets, lengths, blank)
    local host = logits:to("cpu")
    local input = tensor.state(host).buffer.data
    local shape = host:shape()
    local batch, time, classes = unpack(shape)
    local gradient = tensor.empty(shape, "cpu", "float32")
    local output = tensor.state(gradient).buffer.data
    ffi.fill(output, host:numel() * ffi.sizeof("float"))
    local total_loss = 0

    for sample, frames in ipairs(lengths) do
        local target = targets[sample]
        local labels = { blank }
        for _, label in ipairs(target) do
            labels[#labels + 1], labels[#labels + 2] = label, blank
        end
        local states, io_base = #labels, (sample - 1) * time * classes
        local probabilities, scales, advance = {}, {}, {}
        local alpha = ffi.new("double[?]", frames * states)
        local previous = { [0] = 1 }
        local scale = 1 / (batch * math.max(#target, 1))
        local log_likelihood = 0

        for s = 0, states - 1 do
            advance[s] = s + 2 < states and labels[s + 3] ~= blank and labels[s + 3] ~= labels[s + 1]
        end
        for frame = 0, frames - 1 do
            local offset, maximum = io_base + frame * classes, -math.huge
            for c = 0, classes - 1 do maximum = math.max(maximum, input[offset + c]) end
            local p, total = {}, 0
            for c = 1, classes do
                p[c] = math.exp(input[offset + c - 1] - maximum)
                total = total + p[c]
            end
            for c = 1, classes do p[c] = p[c] / total end
            probabilities[frame] = p

            -- Scatter each state to its legal destinations, then emit labels.
            local incoming = {}
            for s = 0, states - 1 do
                local mass = previous[s] or 0
                incoming[s] = (incoming[s] or 0) + mass
                if s + 1 < states then incoming[s + 1] = (incoming[s + 1] or 0) + mass end
                if advance[s] then incoming[s + 2] = (incoming[s + 2] or 0) + mass end
            end
            local norm, at = 0, frame * states
            for s = 0, states - 1 do
                previous[s] = incoming[s] * p[labels[s + 1]]
                norm = norm + previous[s]
            end
            assert(norm > 0, "reference CTC has no reachable states")
            scales[frame] = norm
            log_likelihood = log_likelihood + math.log(norm)
            for s = 0, states - 1 do
                previous[s] = previous[s] / norm
                alpha[at + s] = previous[s]
            end
        end

        local end_mass = previous[states - 1] + (previous[states - 2] or 0)
        assert(end_mass > 0, "reference CTC has no valid final alignment")
        total_loss = total_loss - scale * (log_likelihood + math.log(end_mass))
        local beta = { [states - 1] = 1 }
        if states > 1 then beta[states - 2] = 1 end
        for frame = frames - 1, 0, -1 do
            local p, posterior, incoming = probabilities[frame], {}, {}
            for s = 0, states - 1 do
                local label = labels[s + 1]
                local suffix = beta[s] or 0
                posterior[label] = (posterior[label] or 0) + alpha[frame * states + s] * suffix
                incoming[s] = suffix * p[label] / scales[frame]
            end
            for c = 1, classes do
                output[io_base + frame * classes + c - 1] = scale * (p[c] - (posterior[c] or 0) / end_mass)
            end
            for s = 0, states - 1 do
                beta[s] = incoming[s] + (incoming[s + 1] or 0) + (advance[s] and incoming[s + 2] or 0)
            end
        end
    end
    return total_loss, gradient
end
