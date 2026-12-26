-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local chat = {}

local roles = { system = true, user = true, assistant = true }
local default_template = { im_start = "<|im_start|>", im_end = "<|im_end|>", newline = "\n" }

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

local function exact_integer(value, label, minimum, maximum)
    assert(type(value) == "number" and value == value and value == math.floor(value)
        and value >= minimum and value <= maximum,
        label .. " must be an exact integer in range")
    return value
end

local function copy_messages(messages, require_system, require_assistant)
    local count = dense_array(messages, "chat messages")
    local copied, seen_system, has_assistant, non_system = {}, false, false, 0
    for index = 1, count do
        local message = messages[index]
        assert(type(message) == "table", "chat message must be a table")
        for key in pairs(message) do
            assert(key == "role" or key == "content", "unknown chat message field: " .. tostring(key))
        end
        assert(type(message.role) == "string" and roles[message.role],
            "chat message role must be system, user, or assistant")
        assert(type(message.content) == "string" and message.content ~= "",
            "chat message content must be a nonempty string")
        assert(message.content:match("%S") ~= nil,
            "chat message content must contain non-whitespace text")
        if message.role == "system" then
            assert(index == 1 and not seen_system, "chat system message must be first and unique")
            seen_system = true
        else
            assert(not (index == 1 and message.role == "assistant"),
                "chat conversation must start with system or user")
            non_system = non_system + 1
            local expected = non_system % 2 == 1 and "user" or "assistant"
            assert(message.role == expected,
                "chat roles must alternate user and assistant after optional system")
            if message.role == "assistant" then has_assistant = true end
        end
        copied[index] = { role = message.role, content = message.content }
    end
    if count == 1 and copied[1].role == "system" then
        error("chat conversation requires at least one user message", 0)
    end
    assert(non_system >= 1, "chat conversation requires at least one user message")
    if require_system then
        assert(copied[1].role == "system", "chat conversation requires a system message")
    end
    if require_assistant then
        assert(has_assistant, "chat conversation requires at least one assistant message")
    end
    return copied
end

local function parse_flags(options, allowed, label)
    assert(options == nil or type(options) == "table", label .. " options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(allowed[key], "unknown " .. label .. " option: " .. tostring(key))
    end
    local require_system = options.require_system
    if require_system == nil then require_system = false end
    assert(type(require_system) == "boolean", label .. " require_system must be a boolean")
    local require_assistant = options.require_assistant
    if require_assistant == nil then require_assistant = false end
    assert(type(require_assistant) == "boolean", label .. " require_assistant must be a boolean")
    return options, require_system, require_assistant
end

local function parse_add_generation_prompt(options, label)
    local value = options.add_generation_prompt
    if value == nil then return false end
    assert(type(value) == "boolean", label .. " add_generation_prompt must be a boolean")
    return value
end

local function parse_template(value, allow_ids)
    if value == nil then value = {} end
    assert(type(value) == "table", "chat template must be a table")
    for key in pairs(value) do
        assert(key == "im_start" or key == "im_end" or key == "newline",
            "unknown chat template field: " .. tostring(key))
    end
    local result = {}
    for _, name in ipairs({ "im_start", "im_end", "newline" }) do
        local marker = value[name]
        if marker == nil then marker = default_template[name] end
        if type(marker) == "number" then
            assert(allow_ids, "chat render template markers must be strings")
            assert(marker == marker and marker == math.floor(marker)
                and marker >= 1 and marker < 2^53,
                "chat template " .. name .. " must be a positive token ID or nonempty string")
            result[name] = marker
        else
            assert(type(marker) == "string" and marker ~= "",
                "chat template " .. name
                    .. (allow_ids and " must be a positive token ID or nonempty string"
                        or " must be a nonempty string"))
            result[name] = marker
        end
    end
    return result
end

function chat.validate(messages, options)
    capture.require_eager("validating chat messages")
    replay.reject("validating chat messages")
    local _, require_system, require_assistant = parse_flags(options,
        { require_system = true, require_assistant = true }, "chat validation")
    return copy_messages(messages, require_system, require_assistant)
end

function chat.render(messages, options)
    capture.require_eager("rendering chat messages")
    replay.reject("rendering chat messages")
    local parsed, require_system, require_assistant = parse_flags(options,
        { require_system = true, require_assistant = true, template = true,
            add_generation_prompt = true }, "chat render")
    local normalized = copy_messages(messages, require_system, require_assistant)
    local template = parse_template(parsed.template, false)
    local add_generation_prompt = parse_add_generation_prompt(parsed, "chat render")
    if add_generation_prompt then
        assert(normalized[#normalized].role == "user",
            "add_generation_prompt requires the conversation to end with a user message")
    end
    local parts = {}
    for _, message in ipairs(normalized) do
        parts[#parts + 1] = template.im_start .. message.role .. template.newline
            .. message.content .. template.im_end .. template.newline
    end
    if add_generation_prompt then
        parts[#parts + 1] = template.im_start .. "assistant" .. template.newline
    end
    return table.concat(parts)
end

local function encoded_segment(tokenizer, text, label)
    local ok, ids = pcall(function()
        return tokenizer:encode(text, { add_special_tokens = false })
    end)
    assert(ok, "chat tokenizer encode failed for " .. label .. ": " .. tostring(ids))
    local count = dense_array(ids, "chat " .. label .. " token IDs", true)
    assert(count > 0, "chat " .. label .. " tokenization produced no tokens")
    local copied = {}
    for index = 1, count do
        copied[index] = exact_integer(ids[index], "chat " .. label .. " token ID", 1, 2^53 - 1)
    end
    return copied
end

local function resolve_marker(tokenizer, value, label)
    if type(value) == "number" then return { value } end
    return encoded_segment(tokenizer, value, "template " .. label)
end

function chat.encode(messages, options)
    capture.require_eager("encoding chat messages")
    replay.reject("encoding chat messages")
    local parsed, require_system, require_assistant = parse_flags(options,
        { require_system = true, require_assistant = true, template = true,
            add_generation_prompt = true, tokenizer = true, device = true,
            ignore_index = true }, "chat encode")
    local tokenizer = parsed.tokenizer
    assert(type(tokenizer) == "table" and type(tokenizer.encode) == "function",
        "chat encode requires a tokenizer with encode(text, options)")
    local normalized = copy_messages(messages, require_system, require_assistant)
    local template = parse_template(parsed.template, true)
    local add_generation_prompt = parse_add_generation_prompt(parsed, "chat encode")
    if add_generation_prompt then
        assert(normalized[#normalized].role == "user",
            "add_generation_prompt requires the conversation to end with a user message")
    end
    local device = parsed.device == nil and "cpu" or parsed.device
    assert(device == "cpu" or device == "cuda", "chat device must be cpu or cuda")
    local ignore_index = parsed.ignore_index == nil and -100 or parsed.ignore_index
    exact_integer(ignore_index, "chat ignore_index", -2^53 + 1, 2^53 - 1)
    local start_ids = resolve_marker(tokenizer, template.im_start, "im_start")
    local end_ids = resolve_marker(tokenizer, template.im_end, "im_end")
    local newline_ids = resolve_marker(tokenizer, template.newline, "newline")
    local role_cache = {}
    local function role_ids(role)
        if role_cache[role] == nil then
            role_cache[role] = encoded_segment(tokenizer, role, "role " .. role)
        end
        return role_cache[role]
    end
    local tokens, masks = {}, {}
    local function append(ids, bit)
        for index = 1, #ids do
            tokens[#tokens + 1] = ids[index]
            masks[#masks + 1] = bit
        end
    end
    for _, message in ipairs(normalized) do
        local bit = message.role == "assistant" and 1 or 0
        append(start_ids, bit)
        append(role_ids(message.role), bit)
        append(newline_ids, bit)
        append(encoded_segment(tokenizer, message.content, "message content"), bit)
        append(end_ids, bit)
        append(newline_ids, bit)
    end
    if add_generation_prompt then
        append(start_ids, 0)
        append(role_ids("assistant"), 0)
        append(newline_ids, 0)
    end
    assert(#tokens < 2^53, "chat token count exceeds exact integer range")
    local labels, supervised = {}, 0
    for index = 1, #tokens do
        if masks[index] == 1 then
            labels[index] = tokens[index]
            supervised = supervised + 1
        else
            labels[index] = ignore_index
        end
    end
    local opts = { dtype = "int64", device = device }
    return {
        input_ids = tensor.new_indices(tokens, { #tokens }, opts),
        assistant_masks = tensor.new_indices(masks, { #masks }, opts),
        labels = tensor.new_indices(labels, { #labels }, opts),
        token_count = #tokens,
        supervised_tokens = supervised,
        ignored_tokens = #tokens - supervised,
        ignore_index = ignore_index,
        add_generation_prompt = add_generation_prompt,
    }
end


local encode_fields = { require_system = true, require_assistant = true, template = true,
    add_generation_prompt = true, tokenizer = true, device = true, ignore_index = true }
local batch_fields = { require_system = true, require_assistant = true, template = true,
    add_generation_prompt = true, tokenizer = true, device = true, ignore_index = true,
    max_length = true, truncation_side = true, pad_token_id = true }

local function batch_list(value, label)
    assert(type(value) == "table", label .. " must be a dense array")
    assert(getmetatable(value) == nil, label .. " must be a dense array")
    local count = 0
    for key in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key <= #value and key % 1 == 0,
            label .. " must be a dense array")
        count = count + 1
    end
    assert(count == #value and count > 0, label .. " must be a non-empty dense array")
    return count
end

function chat.encode_batch(conversations, options)
    capture.require_eager("encoding chat batch")
    replay.reject("encoding chat batch")
    assert(options == nil or type(options) == "table", "chat encode_batch options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(batch_fields[key], "unknown chat encode_batch option: " .. tostring(key))
    end
    local count = batch_list(conversations, "chat encode_batch conversations")
    local max_length = options.max_length
    if max_length ~= nil then
        exact_integer(max_length, "chat encode_batch max_length", 1, 2^53 - 1)
    end
    local truncation_side = options.truncation_side
    if truncation_side == nil then truncation_side = "right" end
    assert(truncation_side == "left" or truncation_side == "right",
        "chat encode_batch truncation_side must be 'left' or 'right'")
    local pad_token_id = options.pad_token_id
    if pad_token_id == nil then pad_token_id = 0 end
    exact_integer(pad_token_id, "chat encode_batch pad_token_id", 0, 2^53 - 1)
    local per_options = {}
    for key, value in pairs(options) do
        if encode_fields[key] then per_options[key] = value end
    end
    local rows, lengths = {}, {}
    local max_width, token_count, supervised_tokens, ignore_index, add_generation_prompt = 0, 0, 0, nil, nil
    for index = 1, count do
        local encoded = chat.encode(conversations[index], per_options)
        ignore_index = ignore_index or encoded.ignore_index
        add_generation_prompt = encoded.add_generation_prompt
        local ids = encoded.input_ids:to_table({ flat = true })
        local masks = encoded.assistant_masks:to_table({ flat = true })
        local labels = encoded.labels:to_table({ flat = true })
        local start, stop = 1, #ids
        if max_length ~= nil and #ids > max_length then
            if truncation_side == "left" then
                start = #ids - max_length + 1
            else
                stop = max_length
            end
        end
        local row = { ids = {}, masks = {}, labels = {} }
        for position = start, stop do
            row.ids[#row.ids + 1] = tonumber(ids[position])
            row.masks[#row.masks + 1] = tonumber(masks[position])
            row.labels[#row.labels + 1] = tonumber(labels[position])
        end
        assert(#row.ids > 0, "chat encode_batch conversation produced no tokens")
        lengths[index] = #row.ids
        if #row.ids > max_width then max_width = #row.ids end
        token_count = token_count + #row.ids
        for _, bit in ipairs(row.masks) do
            if bit == 1 then supervised_tokens = supervised_tokens + 1 end
        end
        rows[index] = row
    end
    local device = per_options.device == nil and "cpu" or per_options.device
    assert(device == "cpu" or device == "cuda", "chat device must be cpu or cuda")
    local flat_ids, flat_masks, flat_labels, flat_attention = {}, {}, {}, {}
    for index = 1, count do
        local row = rows[index]
        for column = 1, max_width do
            if column <= lengths[index] then
                flat_ids[#flat_ids + 1] = row.ids[column]
                flat_masks[#flat_masks + 1] = row.masks[column]
                flat_labels[#flat_labels + 1] = row.labels[column]
                flat_attention[#flat_attention + 1] = 1
            else
                flat_ids[#flat_ids + 1] = pad_token_id
                flat_masks[#flat_masks + 1] = 0
                flat_labels[#flat_labels + 1] = ignore_index
                flat_attention[#flat_attention + 1] = 0
            end
        end
    end
    local tensor_options = { dtype = "int64", device = device }
    return {
        input_ids = tensor.new_indices(flat_ids, { count, max_width }, tensor_options),
        assistant_masks = tensor.new_indices(flat_masks, { count, max_width }, tensor_options),
        attention_mask = tensor.new_indices(flat_attention, { count, max_width }, tensor_options),
        labels = tensor.new_indices(flat_labels, { count, max_width }, tensor_options),
        lengths = tensor.new_indices(lengths, { count }, tensor_options),
        batch_size = count,
        width = max_width,
        token_count = token_count,
        supervised_tokens = supervised_tokens,
        padding_tokens = count * max_width - token_count,
        ignore_index = ignore_index,
        add_generation_prompt = add_generation_prompt,
        pad_token_id = pad_token_id,
    }
end

return chat
