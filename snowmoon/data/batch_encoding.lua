-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local devices = require("snowmoon.core.device")
local tensor = require("snowmoon.core.tensor")

local batch = {}

local function check_options(options, allowed, name)
    if options == nil then return {} end
    assert(type(options) == "table", name .. " options must be a table")
    for key in pairs(options) do
        assert(allowed[key], "unknown " .. name .. " option: " .. tostring(key))
    end
    return options
end

local function default(value, fallback)
    if value == nil then return fallback end
    return value
end

local batch_encode_options = {
    add_special_tokens = true, max_length = true, truncation = true,
    padding = true, padding_side = true, truncation_side = true,
    pad_token_id = true, pad_to_multiple_of = true,
    return_attention_mask = true, return_token_type_ids = true,
    return_tensors = true, device = true, dtype = true, return_lengths = true, return_special_tokens_mask = true,
    return_overflowing_tokens = true, stride = true,
}
local batch_trigger_options = {
    padding = true, padding_side = true, truncation_side = true,
    pad_token_id = true, pad_to_multiple_of = true,
    return_attention_mask = true, return_token_type_ids = true,
    return_tensors = true, device = true, dtype = true, return_lengths = true, return_special_tokens_mask = true,
    return_overflowing_tokens = true, stride = true,
}

local function batch_positive_integer(value, message)
    assert(type(value) == "number" and value == value and value >= 1 and value < 2^53 and value % 1 == 0, message)
end

local function batch_texts(texts, kind)
    assert(type(texts) == "table", kind .. " encode_batch expects a text array")
    local count = 0
    for key in pairs(texts) do
        assert(type(key) == "number" and key >= 1 and key <= #texts and key % 1 == 0,
            kind .. " encode_batch texts must be a dense array of strings")
        count = count + 1
    end
    assert(count == #texts, kind .. " encode_batch texts must be a dense array of strings")
    assert(#texts > 0, kind .. " encode_batch expects at least one text")
    for index = 1, #texts do
        assert(type(texts[index]) == "string", kind .. " encode_batch texts must be strings")
    end
    return #texts
end

local function batch_special_parts(self, add_special)
    if self._kind == "WordPiece" then
        if not add_special then return {}, {} end
        assert(self._cls_id ~= nil, "WordPiece cls_token is not in vocabulary")
        assert(self._sep_id ~= nil, "WordPiece sep_token is not in vocabulary")
        return { self._cls_id }, { self._sep_id }
    end
    local prefix, suffix = {}, {}
    if add_special and self._add_bos_token and self._bos_id then prefix[1] = self._bos_id end
    if add_special and self._add_eos_token and self._eos_id then suffix[1] = self._eos_id end
    return prefix, suffix
end

local function encode_batch_structured(self, texts, options, kind)
    options = check_options(options, batch_encode_options, kind .. " encode_batch")
    local count = batch_texts(texts, kind)
    local add_special = default(options.add_special_tokens, true)
    assert(type(add_special) == "boolean", kind .. " encode_batch add_special_tokens must be a boolean")

    local raw_padding = options.padding
    local padding_mode
    if raw_padding == nil or raw_padding == false or raw_padding == "do_not_pad" then
        padding_mode = "none"
    elseif raw_padding == true or raw_padding == "longest" then
        padding_mode = "longest"
    elseif raw_padding == "max_length" then
        padding_mode = "max_length"
    else
        assert(false, kind .. " encode_batch padding must be false, true, 'longest', 'max_length', or 'do_not_pad'")
    end
    local padding_side = default(options.padding_side, "right")
    assert(padding_side == "left" or padding_side == "right",
        kind .. " encode_batch padding_side must be 'left' or 'right'")
    local truncation_side = default(options.truncation_side, "right")
    assert(truncation_side == "left" or truncation_side == "right",
        kind .. " encode_batch truncation_side must be 'left' or 'right'")

    local max_length = options.max_length
    if max_length ~= nil then
        batch_positive_integer(max_length, kind .. " encode_batch max_length must be a positive exact integer")
    end
    local raw_truncation = options.truncation
    local truncation_enabled
    if raw_truncation == nil then
        truncation_enabled = max_length ~= nil
    elseif raw_truncation == false or raw_truncation == "do_not_truncate" then
        truncation_enabled = false
    elseif raw_truncation == true or raw_truncation == "longest_first" then
        truncation_enabled = true
    else
        assert(false, kind .. " encode_batch truncation must be a boolean, 'longest_first', or 'do_not_truncate'")
    end
    if truncation_enabled then
        assert(max_length ~= nil, kind .. " encode_batch max_length is required when truncation is enabled")
    end
    if padding_mode == "max_length" then
        assert(max_length ~= nil, kind .. " encode_batch padding='max_length' requires max_length")
    end

    local return_overflowing = default(options.return_overflowing_tokens, false)
    assert(type(return_overflowing) == "boolean",
        kind .. " encode_batch return_overflowing_tokens must be a boolean")
    local stride = options.stride
    if stride ~= nil then
        assert(type(stride) == "number" and stride == stride and stride >= 0 and stride < 2^53
            and stride % 1 == 0, kind .. " encode_batch stride must be a non-negative exact integer")
        assert(return_overflowing, kind .. " encode_batch stride requires return_overflowing_tokens")
    else
        stride = 0
    end
    if return_overflowing then
        assert(truncation_enabled and max_length ~= nil,
            kind .. " encode_batch return_overflowing_tokens requires max_length and truncation")
    end
    local multiple = options.pad_to_multiple_of
    if multiple ~= nil then
        batch_positive_integer(multiple, kind .. " encode_batch pad_to_multiple_of must be a positive exact integer")
        assert(padding_mode ~= "none", kind .. " encode_batch pad_to_multiple_of requires padding")
        if padding_mode == "max_length" then
            assert(max_length % multiple == 0,
                kind .. " encode_batch max_length must be a multiple of pad_to_multiple_of")
        elseif truncation_enabled and max_length ~= nil then
            assert(max_length % multiple == 0,
                kind .. " encode_batch max_length must be a multiple of pad_to_multiple_of when truncation and padding are active")
        end
    end

    local pad_token_id = options.pad_token_id
    if pad_token_id ~= nil then
        assert(type(pad_token_id) == "number" and pad_token_id >= 1 and pad_token_id <= self:vocab_size()
            and pad_token_id % 1 == 0,
            kind .. " encode_batch pad_token_id must be a one-based token ID in the vocabulary")
    end
    if padding_mode ~= "none" and pad_token_id == nil then pad_token_id = self._pad_id end
    if padding_mode ~= "none" then
        assert(pad_token_id ~= nil,
            kind .. " encode_batch padding requires pad_token_id or a pad_token in the vocabulary")
    end

    local return_attention_mask = default(options.return_attention_mask, true)
    local return_token_type_ids = default(options.return_token_type_ids, true)
    local return_lengths = default(options.return_lengths, false)
    local return_special_mask = default(options.return_special_tokens_mask, false)
    assert(type(return_attention_mask) == "boolean",
        kind .. " encode_batch return_attention_mask must be a boolean")
    assert(type(return_token_type_ids) == "boolean",
        kind .. " encode_batch return_token_type_ids must be a boolean")
    assert(type(return_lengths) == "boolean",
        kind .. " encode_batch return_lengths must be a boolean")
    assert(type(return_special_mask) == "boolean",
        kind .. " encode_batch return_special_tokens_mask must be a boolean")
    local return_tensors = options.return_tensors
    if return_tensors == nil or return_tensors == false then
        return_tensors = "lua"
    end
    assert(return_tensors == "lua" or return_tensors == "tensor",
        kind .. " encode_batch return_tensors must be 'lua' or 'tensor'")
    local requested_device = options.device
    local tensor_device
    if requested_device ~= nil then
        assert(return_tensors == "tensor",
            kind .. " encode_batch device requires return_tensors='tensor'")
        assert(type(requested_device) == "string" and requested_device ~= "",
            kind .. " encode_batch device must be a non-empty string")
        tensor_device = devices.normalize(requested_device)
    elseif return_tensors == "tensor" then
        tensor_device = "cpu"
    end
    local tensor_dtype = options.dtype
    if tensor_dtype ~= nil then
        assert(tensor_dtype == "int64" or tensor_dtype == "int32",
            kind .. " encode_batch dtype must be 'int64' or 'int32'")
        assert(return_tensors == "tensor",
            kind .. " encode_batch dtype requires return_tensors='tensor'")
    else
        tensor_dtype = "int64"
    end

    local prefix, suffix = batch_special_parts(self, add_special)
    local prefix_count, suffix_count = #prefix, #suffix
    local content_limit
    if truncation_enabled then
        content_limit = max_length - prefix_count - suffix_count
        assert(content_limit >= 0, kind .. " encode_batch max_length is smaller than the added special tokens")
    end

    if return_overflowing then
        assert(content_limit > 0,
            kind .. " encode_batch max_length must leave room for content tokens when returning overflowing tokens")
        assert(stride < content_limit,
            kind .. " encode_batch stride must be smaller than the available content length")
    end
    local rows, row_samples = {}, {}
    local function append_row(row, sample_index)
        rows[#rows + 1], row_samples[#row_samples + 1] = row, sample_index
    end
    for index = 1, count do
        local full_ids = self:encode(texts[index], { add_special_tokens = add_special })
        local content = {}
        for cursor = prefix_count + 1, #full_ids - suffix_count do
            content[#content + 1] = full_ids[cursor]
        end
        local chunks
        if return_overflowing then
            chunks = {}
            if #content == 0 then
                chunks[1] = {}
            else
                local step = content_limit - stride
                local cursor = 1
                while cursor <= #content do
                    local chunk, last = {}, math.min(#content, cursor + content_limit - 1)
                    for position = cursor, last do chunk[#chunk + 1] = content[position] end
                    chunks[#chunks + 1] = chunk
                    if last >= #content then break end
                    cursor = cursor + step
                end
            end
        else
            if content_limit ~= nil and #content > content_limit then
                local kept = {}
                if truncation_side == "right" then
                    for cursor = 1, content_limit do kept[cursor] = content[cursor] end
                else
                    local first = #content - content_limit + 1
                    for cursor = 1, content_limit do kept[cursor] = content[first + cursor - 1] end
                end
                content = kept
            end
            chunks = { content }
        end
        for _, chunk in ipairs(chunks) do
            local row = {}
            for _, id in ipairs(prefix) do row[#row + 1] = id end
            for _, id in ipairs(chunk) do row[#row + 1] = id end
            for _, id in ipairs(suffix) do row[#row + 1] = id end
            if padding_mode == "max_length" and #row > max_length then
                assert(false, kind .. " encode_batch sequence length " .. #row
                    .. " exceeds max_length " .. max_length .. " without truncation")
            end
            append_row(row, index)
        end
    end
    local row_count = #rows
    local longest = 0
    for index = 1, row_count do
        if #rows[index] > longest then longest = #rows[index] end
    end
    local target
    if padding_mode == "longest" then
        target = longest
    elseif padding_mode == "max_length" then
        target = max_length
    end
    if target ~= nil and multiple ~= nil and target > 0 and target % multiple ~= 0 then
        target = target + (multiple - target % multiple)
    end

    local ids_rows, mask_rows, type_rows, special_rows, row_lengths = {}, {}, {}, {}, {}
    for index = 1, row_count do
        local row = rows[index]
        local pad_count = target ~= nil and target - #row or 0
        assert(pad_count >= 0, kind .. " encode_batch sequence length exceeds padding target")
        local ids, mask, types, special = {}, {}, {}, {}
        row_lengths[index] = #row
        local function append_padding()
            for _ = 1, pad_count do
                ids[#ids + 1] = pad_token_id
                mask[#mask + 1] = 0
                types[#types + 1] = 0
                special[#special + 1] = 0
            end
        end
        local function append_values(values, special_bit, count_values)
            for cursor = 1, count_values do
                ids[#ids + 1] = values[cursor]
                mask[#mask + 1] = 1
                types[#types + 1] = 0
                special[#special + 1] = special_bit
            end
        end
        if padding_mode ~= "none" and padding_side == "left" then append_padding() end
        append_values(row, 0, #row)
        -- Mark configured wrapper special tokens at the ends of the content row.
        for cursor = 1, prefix_count do special[cursor + (padding_side == "left" and padding_mode ~= "none" and pad_count or 0)] = 1 end
        local row_offset = padding_side == "left" and padding_mode ~= "none" and pad_count or 0
        local suffix_start = row_offset + #row - suffix_count + 1
        for cursor = suffix_start, row_offset + #row do
            if cursor >= row_offset + 1 then special[cursor] = 1 end
        end
        if padding_mode ~= "none" and padding_side == "right" then append_padding() end
        ids_rows[index], mask_rows[index], type_rows[index], special_rows[index] =
            ids, mask, types, special
    end

    local result = { input_ids = ids_rows }
    if return_attention_mask then result.attention_mask = mask_rows end
    if return_token_type_ids then result.token_type_ids = type_rows end
    if return_lengths then result.lengths = row_lengths end
    if return_special_mask then result.special_tokens_mask = special_rows end
    if return_overflowing then result.overflow_to_sample_mapping = row_samples end
    if return_tensors == "tensor" then
        local width = #ids_rows[1]
        for index = 2, row_count do
            assert(#ids_rows[index] == width,
                kind .. " encode_batch cannot return tensors for variable-length sequences; enable padding")
        end
        local function make_tensor(field_rows)
            local flat, cursor = {}, 0
            for row_index = 1, #field_rows do
                local row = field_rows[row_index]
                for column = 1, #row do
                    cursor = cursor + 1
                    flat[cursor] = row[column]
                end
            end
            return tensor.new(flat, { #field_rows, width }, { dtype = tensor_dtype, device = tensor_device })
        end
        result.input_ids = make_tensor(ids_rows)
        if return_attention_mask then result.attention_mask = make_tensor(mask_rows) end
        if return_token_type_ids then result.token_type_ids = make_tensor(type_rows) end
        if return_lengths then
            result.lengths = tensor.new(row_lengths, { row_count }, { dtype = tensor_dtype, device = tensor_device })
        end
        if return_special_mask then result.special_tokens_mask = make_tensor(special_rows) end
        if return_overflowing then
            result.overflow_to_sample_mapping = tensor.new(row_samples, { row_count },
                { dtype = tensor_dtype, device = tensor_device })
        end
    end
    return result
end

function batch.encode_batch(self, texts, options, kind)
    local batch_mode = false
    if options ~= nil then
        assert(type(options) == "table", kind .. " encode_batch options must be a table")
        for name in pairs(batch_trigger_options) do
            if options[name] ~= nil then
                batch_mode = true
                break
            end
        end
    end
    if batch_mode then return encode_batch_structured(self, texts, options, kind) end
    assert(type(texts) == "table", kind .. " encode_batch expects a text array")
    local result = {}
    for index = 1, #texts do result[index] = self:encode(texts[index], options) end
    return result
end


return batch
