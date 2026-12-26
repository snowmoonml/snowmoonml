-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.sft_contracts")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")

local function list_tensor(value)
    local flat = value:to("cpu"):to_table({ flat = true })
    local result = {}
    for index = 1, #flat do result[index] = tonumber(flat[index]) end
    return result
end

local function list_equal(actual, expected, label)
    assert(#actual == #expected, label .. " length")
    for index = 1, #expected do
        assert(actual[index] == expected[index],
            ("%s [%d]: expected %s got %s"):format(label, index, tostring(expected[index]), tostring(actual[index])))
    end
end

local char_tokenizer = {}
function char_tokenizer:encode(text, options)
    if options ~= nil then
        assert(type(options) == "table", "char tokenizer options must be a table")
        assert(options.add_special_tokens == false or options.add_special_tokens == nil,
            "char tokenizer only supports add_special_tokens=false")
    end
    local ids = {}
    for index = 1, #text do
        local char = text:sub(index, index)
        ids[index] = assert(fixture.char_ids[char], "char tokenizer is missing character: " .. char)
    end
    return ids
end

local marker_tokenizer = {}
function marker_tokenizer:encode(text, options)
    if text == "<|im_start|>" then return { fixture.special_ids.im_start } end
    if text == "<|im_end|>" then return { fixture.special_ids.im_end } end
    if text == "\n" then return { fixture.special_ids.newline } end
    return char_tokenizer:encode(text, options)
end

local template = fixture.special_ids
for _, case in ipairs(fixture.cases) do
    local validate_options = {
        require_system = case.require_system, require_assistant = case.require_assistant,
    }
    local normalized = sm.data.chat.validate(case.messages, validate_options)
    assert(#normalized == #case.messages)
    for index = 1, #normalized do
        assert(normalized[index].role == case.messages[index].role
            and normalized[index].content == case.messages[index].content)
        assert(normalized[index] ~= case.messages[index], "validate must copy message tables")
    end

    local rendered = sm.data.chat.render(case.messages, {
        require_system = case.require_system, require_assistant = case.require_assistant,
        add_generation_prompt = case.add_generation_prompt,
    })
    assert(rendered == case.rendered, "default ChatML render mismatch for " .. case.name)

    local encoded = sm.data.chat.encode(case.messages, {
        tokenizer = char_tokenizer, template = template,
        require_system = case.require_system, require_assistant = case.require_assistant,
        add_generation_prompt = case.add_generation_prompt, device = device,
    })
    assert(encoded.input_ids:dtype() == "int64" and encoded.input_ids:device() == device)
    assert(encoded.assistant_masks:dtype() == "int64" and encoded.assistant_masks:device() == device)
    assert(encoded.labels:dtype() == "int64" and encoded.labels:device() == device)
    list_equal(list_tensor(encoded.input_ids), case.tokens, case.name .. " input_ids")
    list_equal(list_tensor(encoded.assistant_masks), case.masks, case.name .. " assistant_masks")
    list_equal(list_tensor(encoded.labels), case.labels, case.name .. " labels")
    assert(encoded.token_count == #case.tokens)
    assert(encoded.supervised_tokens == case.supervised_tokens)
    assert(encoded.ignored_tokens == #case.tokens - case.supervised_tokens)
    assert(encoded.ignore_index == fixture.ignore_index)

    local marker_encoded = sm.data.chat.encode(case.messages, {
        tokenizer = marker_tokenizer,
        require_system = case.require_system, require_assistant = case.require_assistant,
        add_generation_prompt = case.add_generation_prompt, device = device,
    })
    list_equal(list_tensor(marker_encoded.input_ids), case.tokens,
        case.name .. " string-marker input_ids")
    list_equal(list_tensor(marker_encoded.labels), case.labels,
        case.name .. " string-marker labels")
end

-- Assistant-only labels integrate with cross_entropy and ignore_index.
local loss_case = fixture.loss_case
local loss_input = fixture.cases[1]
local encoded_loss = sm.data.chat.encode(loss_input.messages, {
    tokenizer = char_tokenizer, template = template, device = device,
})
local length = encoded_loss.token_count
assert(length == #loss_input.tokens)
local logits = sm.tensor(loss_case.logits, loss_case.shape, { device = device, dtype = "float32" })
local shifted_logits = logits:slice(2, 1, length - 1):contiguous():reshape({ length - 1, fixture.vocab_size })
local shifted_labels = encoded_loss.labels:slice(1, 2, length):contiguous()
local loss = sm.nn.cross_entropy(shifted_logits, shifted_labels, { ignore_index = fixture.ignore_index })
assert(loss_case.active_targets == loss_input.supervised_tokens)
assert(math.abs(loss:get() - loss_case.expected_loss) <= 2e-4,
    ("assistant loss expected %.9g got %.9g"):format(loss_case.expected_loss, loss:get()))

-- Negative control: changing logits at ignored positions does not change loss.
local ignored_logits_values = {}
local logits_table = logits:to("cpu"):to_table()[1]
for position = 1, length do
    for token = 1, fixture.vocab_size do
        local value = logits_table[position][token]
        if position < length and loss_input.labels[position + 1] == fixture.ignore_index and token == 1 then
            value = value + 4.0
        end
        ignored_logits_values[#ignored_logits_values + 1] = value
    end
end
local ignored_logits = sm.tensor(ignored_logits_values, loss_case.shape, { device = device, dtype = "float32" })
local ignored_loss = sm.nn.cross_entropy(
    ignored_logits:slice(2, 1, length - 1):contiguous():reshape({ length - 1, fixture.vocab_size }),
    shifted_labels, { ignore_index = fixture.ignore_index })
assert(math.abs(ignored_loss:get() - loss:get()) <= 1e-6,
    "masked target logits must not affect assistant loss")

-- Positive control: changing an active target prediction changes the loss.
local active_logits_values = {}
for index = 1, #ignored_logits_values do active_logits_values[index] = ignored_logits_values[index] end
local active_position = nil
for position = 1, length - 1 do
    if loss_input.labels[position + 1] ~= fixture.ignore_index then active_position = position break end
end
assert(active_position ~= nil)
local active_offset = (active_position - 1) * fixture.vocab_size + loss_input.labels[active_position + 1]
active_logits_values[active_offset] = active_logits_values[active_offset] - 3.0
local active_logits = sm.tensor(active_logits_values, loss_case.shape, { device = device, dtype = "float32" })
local active_loss = sm.nn.cross_entropy(
    active_logits:slice(2, 1, length - 1):contiguous():reshape({ length - 1, fixture.vocab_size }),
    shifted_labels, { ignore_index = fixture.ignore_index })
assert(active_loss:get() > loss:get() + 1e-4, "active assistant labels must affect loss")

-- Validation, formatting, template, and option errors.
local valid_messages = {
    { role = "user", content = "hello" },
    { role = "assistant", content = "world" },
}
check.fails("chat messages must be non-empty", function() sm.data.chat.validate({}) end)
check.fails("chat messages must be a dense array", function()
    sm.data.chat.validate({ [2] = { role = "user", content = "x" } })
end)
check.fails("chat message content must be a nonempty string", function()
    sm.data.chat.validate({ { role = "user", content = "" } })
end)
check.fails("chat message content must contain non-whitespace text", function()
    sm.data.chat.validate({ { role = "user", content = "   " } })
end)
check.fails("chat message role must be system, user, or assistant", function()
    sm.data.chat.validate({ { role = "tool", content = "x" } })
end)
check.fails("unknown chat message field", function()
    sm.data.chat.validate({ { role = "user", content = "x", name = "bad" } })
end)
check.fails("chat conversation must start with system or user", function()
    sm.data.chat.validate({ { role = "assistant", content = "hello" } })
end)
check.fails("chat system message must be first and unique", function()
    sm.data.chat.validate({ { role = "user", content = "hi" }, { role = "system", content = "late" } })
end)
check.fails("chat system message must be first and unique", function()
    sm.data.chat.validate({ { role = "system", content = "one" }, { role = "system", content = "two" } })
end)
check.fails("chat roles must alternate user and assistant after optional system", function()
    sm.data.chat.validate({ { role = "user", content = "one" }, { role = "user", content = "two" } })
end)
check.fails("chat conversation requires at least one user message", function()
    sm.data.chat.validate({ { role = "system", content = "only system" } })
end)
check.fails("chat conversation requires a system message", function()
    sm.data.chat.validate(valid_messages, { require_system = true })
end)
check.fails("chat conversation requires at least one assistant message", function()
    sm.data.chat.validate({ { role = "user", content = "hello" } }, { require_assistant = true })
end)
check.fails("unknown chat validation option", function()
    sm.data.chat.validate(valid_messages, { allow_empty = true })
end)
check.fails("add_generation_prompt requires the conversation to end with a user message", function()
    sm.data.chat.render(valid_messages, { add_generation_prompt = true })
end)
check.fails("chat render template markers must be strings", function()
    sm.data.chat.render({ { role = "user", content = "hi" } }, { template = { im_start = 1 } })
end)
local custom_render = sm.data.chat.render({ { role = "user", content = "hi" } }, {
    template = { im_start = "[S]", im_end = "[/S]", newline = "|" },
})
assert(custom_render == "[S]user|hi[/S]|")
check.fails("unknown chat template field", function()
    sm.data.chat.render({ { role = "user", content = "hi" } }, { template = { extra = "x" } })
end)
check.fails("chat encode requires a tokenizer with encode(text, options)", function()
    sm.data.chat.encode(valid_messages, { template = template })
end)
check.fails("chat template im_start must be a positive token ID or nonempty string", function()
    sm.data.chat.encode(valid_messages, { tokenizer = char_tokenizer, template = { im_start = 0 } })
end)
check.fails("chat template im_end must be a positive token ID or nonempty string", function()
    sm.data.chat.encode(valid_messages, { tokenizer = char_tokenizer, template = { im_end = "" } })
end)
check.fails("chat device must be cpu or cuda", function()
    sm.data.chat.encode(valid_messages, { tokenizer = char_tokenizer, template = template,
        device = "metal" })
end)
local empty_tokenizer = { encode = function() return {} end }
check.fails("tokenization produced no tokens", function()
    sm.data.chat.encode({ { role = "user", content = "hi" } }, {
        tokenizer = empty_tokenizer, template = template, device = device,
    })
end)
check.fails("chat ignore_index must be an exact integer in range", function()
    sm.data.chat.encode(valid_messages, { tokenizer = char_tokenizer, template = template,
        ignore_index = 1.5, device = device })
end)

do
    local first = fixture.cases[1]
    local second = fixture.cases[2]
    local encoded = sm.data.chat.encode_batch({ first.messages, second.messages }, {
        tokenizer = char_tokenizer, template = template, device = device,
        pad_token_id = fixture.pad_id,
    })
    assert(encoded.batch_size == 2 and encoded.width == math.max(#first.tokens, #second.tokens))
    assert(encoded.token_count == #first.tokens + #second.tokens)
    assert(encoded.supervised_tokens == first.supervised_tokens + second.supervised_tokens)
    assert(encoded.padding_tokens == 2 * encoded.width - encoded.token_count)
    assert(encoded.pad_token_id == fixture.pad_id and encoded.ignore_index == fixture.ignore_index)
    local function row_values(tensor, row, width)
        local result = {}
        for column = 1, width do result[column] = tonumber(tensor:get(row, column)) end
        return result
    end
    local function expect_row(row, tokens, masks, labels, width)
        local expected_ids, expected_masks, expected_labels, expected_attention = {}, {}, {}, {}
        for index = 1, width do
            if index <= #tokens then
                expected_ids[index], expected_masks[index] = tokens[index], masks[index]
                expected_labels[index], expected_attention[index] = labels[index], 1
            else
                expected_ids[index], expected_masks[index] = fixture.pad_id, 0
                expected_labels[index], expected_attention[index] = fixture.ignore_index, 0
            end
        end
        list_equal(row_values(encoded.input_ids, row, width), expected_ids, "batch input_ids " .. row)
        list_equal(row_values(encoded.assistant_masks, row, width), expected_masks, "batch masks " .. row)
        list_equal(row_values(encoded.labels, row, width), expected_labels, "batch labels " .. row)
        list_equal(row_values(encoded.attention_mask, row, width), expected_attention, "batch attention " .. row)
    end
    expect_row(1, first.tokens, first.masks, first.labels, encoded.width)
    expect_row(2, second.tokens, second.masks, second.labels, encoded.width)
    list_equal({ tonumber(encoded.lengths:get(1)), tonumber(encoded.lengths:get(2)) },
        { #first.tokens, #second.tokens }, "batch lengths")
    local truncated = sm.data.chat.encode_batch({ first.messages, second.messages }, {
        tokenizer = char_tokenizer, template = template, device = device,
        max_length = 8, truncation_side = "right", pad_token_id = 0,
    })
    assert(truncated.width == 8 and truncated.token_count == 16)
    local expected_ids = {}
    for index = 1, 8 do expected_ids[index] = first.tokens[index] end
    list_equal(row_values(truncated.input_ids, 1, 8), expected_ids, "batch right truncation")
    local left = sm.data.chat.encode_batch({ first.messages }, {
        tokenizer = char_tokenizer, template = template, device = device,
        max_length = 8, truncation_side = "left", pad_token_id = 0,
    })
    local expected_left = {}
    for index = 1, 8 do expected_left[index] = first.tokens[#first.tokens - 8 + index] end
    list_equal(row_values(left.input_ids, 1, 8), expected_left, "batch left truncation")
    check.fails("chat encode_batch conversations must be a dense array", function()
        sm.data.chat.encode_batch({ [2] = first.messages }, {
            tokenizer = char_tokenizer, template = template,
        })
    end)
    check.fails("chat encode_batch conversations must be a non-empty dense array", function()
        sm.data.chat.encode_batch({}, { tokenizer = char_tokenizer, template = template })
    end)
    check.fails("unknown chat encode_batch option", function()
        sm.data.chat.encode_batch({ first.messages }, {
            tokenizer = char_tokenizer, template = template, extra = true,
        })
    end)
    check.fails("chat encode_batch max_length must be an exact integer", function()
        sm.data.chat.encode_batch({ first.messages }, {
            tokenizer = char_tokenizer, template = template, max_length = 0,
        })
    end)
    check.fails("chat encode_batch truncation_side must be 'left' or 'right'", function()
        sm.data.chat.encode_batch({ first.messages }, {
            tokenizer = char_tokenizer, template = template, truncation_side = "middle",
        })
    end)
    check.fails("chat encode_batch pad_token_id must be an exact integer", function()
        sm.data.chat.encode_batch({ first.messages }, {
            tokenizer = char_tokenizer, template = template, pad_token_id = -1,
        })
    end)
end

print(("PASS %s chat validation, ChatML rendering, assistant-token masks/labels, loss masking, and errors"):format(device))
