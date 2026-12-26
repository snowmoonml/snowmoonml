-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local fields = { padding_value = true, padding_side = true, return_lengths = true, return_mask = true,
    pad_to_multiple_of = true, max_length = true, truncation_side = true }

return function(sequences, options)
    capture.require_eager("padding sequences")
    replay.reject("padding sequences")
    assert(type(sequences) == "table", "pad_sequence expects a dense sequence array")
    local count = 0
    for key in pairs(sequences) do
        assert(type(key) == "number" and key >= 1 and key <= #sequences and key % 1 == 0,
            "pad_sequence expects a dense sequence array")
        count = count + 1
    end
    assert(count == #sequences, "pad_sequence expects a dense sequence array")
    assert(count > 0, "pad_sequence requires at least one sequence")
    if options == nil then options = {} end
    assert(type(options) == "table", "pad_sequence options must be a table")
    for key in pairs(options) do
        assert(fields[key], "unknown pad_sequence option: " .. tostring(key))
    end
    local padding_value = options.padding_value == nil and 0 or options.padding_value
    local padding_side = options.padding_side or "right"
    assert(padding_side == "right" or padding_side == "left",
        "pad_sequence padding_side must be 'right' or 'left'")
    assert(options.return_lengths == nil or type(options.return_lengths) == "boolean",
        "pad_sequence return_lengths must be a boolean")
    local return_lengths = options.return_lengths == true
    assert(options.return_mask == nil or type(options.return_mask) == "boolean",
        "pad_sequence return_mask must be a boolean")
    local return_mask = options.return_mask == true
    local multiple = options.pad_to_multiple_of
    if multiple ~= nil then
        assert(type(multiple) == "number" and multiple >= 1 and multiple < 2^53 and multiple % 1 == 0,
            "pad_sequence pad_to_multiple_of must be a positive exact integer")
    end
    local max_length_limit = options.max_length
    if max_length_limit ~= nil then
        assert(type(max_length_limit) == "number" and max_length_limit >= 1 and max_length_limit < 2^53
            and max_length_limit % 1 == 0, "pad_sequence max_length must be a positive exact integer")
    end
    local truncation_side = options.truncation_side or "right"
    assert(truncation_side == "right" or truncation_side == "left",
        "pad_sequence truncation_side must be 'right' or 'left'")
    local first = assert(tensor.state(sequences[1]), "pad_sequence expects tensors")
    local rank = #first.shape
    assert(rank >= 1, "pad_sequence expects sequences with at least one dimension")
    local trailing = {}
    for axis = 2, rank do trailing[#trailing + 1] = first.shape[axis] end
    local max_length = 0
    local lengths = {}
    for index = 1, count do
        local state = assert(tensor.state(sequences[index]), "pad_sequence expects tensors")
        assert(#state.shape == rank, "pad_sequence sequence ranks must match")
        assert(state.buffer.dtype == first.buffer.dtype and state.buffer.device == first.buffer.device,
            "pad_sequence sequences must share dtype and device")
        for axis = 2, rank do
            assert(state.shape[axis] == trailing[axis - 1], "pad_sequence trailing dimensions must match")
        end
        local effective = state.shape[1]
        if max_length_limit ~= nil and effective > max_length_limit then effective = max_length_limit end
        lengths[index] = effective
        if effective > max_length then max_length = effective end
    end
    if multiple ~= nil and max_length > 0 then
        max_length = math.ceil(max_length / multiple) * multiple
        assert(max_length < 2^51, "pad_sequence padded length exceeds tensor allocation range")
    end
    local shape = { count, max_length }
    for _, extent in ipairs(trailing) do shape[#shape + 1] = extent end
    local output = tensor.full(shape, padding_value, { device = first.buffer.device, dtype = first.buffer.dtype })
    local mask = return_mask and tensor.full({ count, max_length }, false,
        { device = first.buffer.device, dtype = "bool" }) or nil
    tape.no_grad(function()
        for index = 1, count do
            local sequence = sequences[index]
            local original = sequence:shape()[1]
            local length = lengths[index]
            if length > 0 then
                local source = sequence
                if original > length then
                    local first = truncation_side == "left" and (original - length + 1) or 1
                    source = sequence:slice(1, first, first + length - 1)
                end
                local start = padding_side == "left" and (max_length - length + 1) or 1
                output:select(1, index):slice(1, start, start + length - 1):copy_(source)
                if mask then
                    mask:select(1, index):slice(1, start, start + length - 1):copy_(
                        tensor.full({ length }, true, { device = first.buffer.device, dtype = "bool" }))
                end
            end
        end
    end)
    local lengths_tensor = return_lengths
        and tensor.new_indices(lengths, { count }, { device = first.buffer.device }) or nil
    if return_lengths and return_mask then return output, lengths_tensor, mask end
    if return_lengths then return output, lengths_tensor end
    if return_mask then return output, mask end
    return output
end
