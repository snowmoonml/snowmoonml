-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local joining = require("snowmoon.ops.primitives.concat")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local fields = { length = true, padding_value = true, separator = true, drop_last = true,
    return_lengths = true, return_mask = true, return_document_ids = true, return_position_ids = true }

return function(sequences, options)
    capture.require_eager("packing sequences")
    replay.reject("packing sequences")
    assert(type(sequences) == "table", "pack_sequences expects a dense sequence array")
    local count = 0
    for key in pairs(sequences) do
        assert(type(key) == "number" and key >= 1 and key <= #sequences and key % 1 == 0,
            "pack_sequences expects a dense sequence array")
        count = count + 1
    end
    assert(count == #sequences, "pack_sequences expects a dense sequence array")
    assert(count > 0, "pack_sequences requires at least one sequence")
    if options == nil then options = {} end
    assert(type(options) == "table", "pack_sequences options must be a table")
    for key in pairs(options) do
        assert(fields[key], "unknown pack_sequences option: " .. tostring(key))
    end
    local length = options.length
    assert(type(length) == "number" and length >= 1 and length < 2^53 and length % 1 == 0,
        "pack_sequences length must be a positive exact integer")
    local drop_last = options.drop_last == true
    assert(options.drop_last == nil or type(options.drop_last) == "boolean",
        "pack_sequences drop_last must be a boolean")
    assert(options.return_lengths == nil or type(options.return_lengths) == "boolean",
        "pack_sequences return_lengths must be a boolean")
    local return_lengths = options.return_lengths == true
    assert(options.return_mask == nil or type(options.return_mask) == "boolean",
        "pack_sequences return_mask must be a boolean")
    local return_mask = options.return_mask == true
    assert(options.return_document_ids == nil or type(options.return_document_ids) == "boolean",
        "pack_sequences return_document_ids must be a boolean")
    local return_document_ids = options.return_document_ids == true
    assert(options.return_position_ids == nil or type(options.return_position_ids) == "boolean",
        "pack_sequences return_position_ids must be a boolean")
    local return_position_ids = options.return_position_ids == true
    local first = assert(tensor.state(sequences[1]), "pack_sequences expects tensors")
    assert(#first.shape == 1, "pack_sequences expects 1D sequences")
    local format, target = first.buffer.dtype, first.buffer.device
    local function scalar(value, label)
        assert(tensor.state(value) == nil, "pack_sequences " .. label .. " must be a scalar")
        return value
    end
    local padding_value
    if options.padding_value == nil then padding_value = 0
    else padding_value = scalar(options.padding_value, "padding_value") end
    local separator
    if options.separator ~= nil then separator = scalar(options.separator, "separator") end
    local parts, document_parts, position_parts, total, document_count, document_length = {}, {}, {}, 0, 0, 0
    for index = 1, count do
        local sequence = sequences[index]
        local state = assert(tensor.state(sequence), "pack_sequences expects tensors")
        assert(#state.shape == 1, "pack_sequences expects 1D sequences")
        assert(state.buffer.dtype == format and state.buffer.device == target,
            "pack_sequences sequences must share dtype and device")
        if state.count > 0 then
            if separator ~= nil and #parts > 0 then
                parts[#parts + 1] = tensor.full({ 1 }, separator, { device = target, dtype = format })
                if return_document_ids then
                    document_parts[#document_parts + 1] = tensor.full({ 1 }, document_count,
                        { device = target, dtype = "int64" })
                end
                if return_position_ids then
                    position_parts[#position_parts + 1] = tensor.full({ 1 }, document_length + 1,
                        { device = target, dtype = "int64" })
                end
                total = total + 1
            end
            document_count = document_count + 1
            parts[#parts + 1] = sequence
            if return_document_ids then
                document_parts[#document_parts + 1] = tensor.full({ state.count }, document_count,
                    { device = target, dtype = "int64" })
            end
            if return_position_ids then
                position_parts[#position_parts + 1] = tensor.arange(1, state.count + 1,
                    { device = target, dtype = "int64" })
            end
            document_length = state.count
            total = total + state.count
        end
    end
    local rows = drop_last and math.floor(total / length) or math.ceil(total / length)
    local function result(output, lengths_tensor, mask, document_ids, position_ids)
        local values = { output }
        if return_lengths then values[#values + 1] = lengths_tensor end
        if return_mask then values[#values + 1] = mask end
        if return_document_ids then values[#values + 1] = document_ids end
        if return_position_ids then values[#values + 1] = position_ids end
        return unpack(values)
    end
    if rows == 0 or total == 0 then
        local empty = tensor.full({ 0, length }, padding_value, { device = target, dtype = format })
        local empty_lengths = return_lengths and tensor.new_indices({}, { 0 }, { device = target }) or nil
        local empty_mask = return_mask and tensor.full({ 0, length }, false, { device = target, dtype = "bool" }) or nil
        local empty_documents = return_document_ids
            and tensor.full({ 0, length }, 0, { device = target, dtype = "int64" }) or nil
        local empty_positions = return_position_ids
            and tensor.full({ 0, length }, 0, { device = target, dtype = "int64" }) or nil
        return result(empty, empty_lengths, empty_mask, empty_documents, empty_positions)
    end
    local stream, document_stream, position_stream
    if #parts == 1 then
        stream = parts[1]
    else
        stream = joining.concat(parts, 1)
    end
    if return_document_ids then
        if #document_parts == 1 then
            document_stream = document_parts[1]
        else
            document_stream = joining.concat(document_parts, 1)
        end
    end
    if return_position_ids then
        if #position_parts == 1 then
            position_stream = position_parts[1]
        else
            position_stream = joining.concat(position_parts, 1)
        end
    end
    local output = tensor.full({ rows, length }, padding_value, { device = target, dtype = format })
    local row_lengths = {}
    local mask = return_mask and tensor.full({ rows, length }, false, { device = target, dtype = "bool" }) or nil
    local document_ids = return_document_ids
        and tensor.full({ rows, length }, 0, { device = target, dtype = "int64" }) or nil
    local position_ids = return_position_ids
        and tensor.full({ rows, length }, 0, { device = target, dtype = "int64" }) or nil
    tape.no_grad(function()
        for row = 1, rows do
            local start = (row - 1) * length + 1
            local count_in_row = math.min(length, total - start + 1)
            row_lengths[row] = count_in_row
            if count_in_row > 0 then
                local source = stream:slice(1, start, start + count_in_row - 1)
                output:select(1, row):slice(1, 1, count_in_row):copy_(source)
                if mask then
                    mask:select(1, row):slice(1, 1, count_in_row):copy_(
                        tensor.full({ count_in_row }, true, { device = target, dtype = "bool" }))
                end
                if document_ids then
                    document_ids:select(1, row):slice(1, 1, count_in_row):copy_(
                        document_stream:slice(1, start, start + count_in_row - 1))
                end
                if position_ids then
                    position_ids:select(1, row):slice(1, 1, count_in_row):copy_(
                        position_stream:slice(1, start, start + count_in_row - 1))
                end
            end
        end
    end)
    local lengths_tensor = return_lengths
        and tensor.new_indices(row_lengths, { rows }, { device = target }) or nil
    return result(output, lengths_tensor, mask, document_ids, position_ids)
end
