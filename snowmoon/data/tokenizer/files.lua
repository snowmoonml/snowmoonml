-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local text = require("snowmoon.data.tokenizer.text")
local common = require("snowmoon.data.tokenizer.common")

local check_options = common.check_options
local strip_accents = text.strip_accents

local function strip_utf8_bom(text)
    if text:sub(1, 3) == "\239\187\191" then return text:sub(4) end
    return text
end

local function try_read_text(path)
    local file = io.open(path, "rb")
    if not file then return nil end
    local content = file:read("*a")
    file:close()
    if content == nil then return nil end
    return strip_utf8_bom(content)
end

local function read_text(path, label)
    assert(type(path) == "string" and path ~= "" and not path:find("\0", 1, true),
        label .. " path must be a non-empty string")
    local content = try_read_text(path)
    assert(content ~= nil, "could not read " .. label .. " file: " .. path)
    return content
end

local function file_exists(path)
    local file = io.open(path, "rb")
    if not file then return false end
    file:close()
    return true
end

local function join_path(directory, name)
    local last = directory:sub(-1)
    if last == "/" or last == "\\" then return directory .. name end
    return directory .. "/" .. name
end

local function split_text_lines(text)
    local lines = {}
    if text == "" then return lines end
    local position = 1
    while position <= #text do
        local newline = text:find("\n", position, true)
        local line
        if newline then
            line = text:sub(position, newline - 1)
            position = newline + 1
        else
            line = text:sub(position)
            position = #text + 1
        end
        if line:sub(-1) == "\r" then line = line:sub(1, -2) end
        lines[#lines + 1] = line
    end
    return lines
end

local function decode_json_file(content, label)
    local ok, result = pcall(json.decode, content)
    assert(ok, "invalid " .. label .. " JSON: " .. tostring(result))
    return result
end

local function read_optional_json(path, label)
    local content = try_read_text(path)
    if content == nil then return nil end
    local value = decode_json_file(content, label)
    assert(getmetatable(value) == json.object, label .. " must contain a JSON object")
    return value
end

local function load_bpe_vocab_file(path)
    local content = read_text(path, "BPE vocab")
    local value = decode_json_file(content, "BPE vocab")
    assert(getmetatable(value) == json.object, "BPE vocab JSON must be an object")
    local tokens, seen_ids, count = {}, {}, 0
    for token, id in pairs(value) do
        assert(type(token) == "string" and token ~= "", "BPE vocab tokens must be non-empty strings")
        assert(type(id) == "number" and id >= 0 and id < 2^53 and id % 1 == 0,
            "BPE vocab IDs must be non-negative exact integers")
        assert(not seen_ids[id], "BPE vocab contains duplicate ID: " .. tostring(id))
        seen_ids[id] = true
        tokens[#tokens + 1] = { token, id }
        count = count + 1
    end
    assert(count > 0, "BPE vocab file must contain at least one token")
    for id = 0, count - 1 do
        assert(seen_ids[id], "BPE vocab file IDs must be dense starting at zero")
    end
    table.sort(tokens, function(left, right) return left[2] < right[2] end)
    local result, map = {}, {}
    for index, pair in ipairs(tokens) do
        result[index], map[pair[1]] = pair[1], index
    end
    return result, map
end

local function parse_bpe_merges_text(content)
    local lines = split_text_lines(content)
    local merges = {}
    for line_number, line in ipairs(lines) do
        if line:sub(1, 8) ~= "#version" then
            local fields = {}
            local position = 1
            while true do
                local space = line:find(" ", position, true)
                if space then
                    fields[#fields + 1] = line:sub(position, space - 1)
                    position = space + 1
                else
                    fields[#fields + 1] = line:sub(position)
                    break
                end
            end
            assert(#fields == 2 and fields[1] ~= "" and fields[2] ~= "",
                "invalid BPE merges line " .. tostring(line_number) .. ": expected two tokens separated by one space")
            merges[#merges + 1] = { fields[1], fields[2] }
        end
    end
    return merges
end

local function load_bpe_merges_file(path)
    return parse_bpe_merges_text(read_text(path, "BPE merges"))
end

local function load_wordpiece_vocab_file(path)
    local content = read_text(path, "WordPiece vocab")
    local tokens, seen = {}, {}
    for line_number, line in ipairs(split_text_lines(content)) do
        local token = line:gsub("%s+$", "")
        assert(token ~= "", "WordPiece vocab line " .. tostring(line_number) .. " is empty")
        assert(not seen[token], "WordPiece vocab contains duplicate token: " .. token
            .. " on lines " .. tostring(seen[token]) .. " and " .. tostring(line_number))
        seen[token] = line_number
        tokens[#tokens + 1] = token
    end
    assert(#tokens > 0, "WordPiece vocab file is empty")
    return tokens
end

local function load_bpe_options(options)
    options = check_options(options, {
        byte_level = true, lowercase = true, add_prefix_space = true,
        add_bos_token = true, add_eos_token = true, unk_token = true, bos_token = true,
        eos_token = true, special_tokens = true, added_tokens = true,
    }, "load_bpe")
    return options
end

local config_metadata_keys = {
    model_max_length = true, tokenizer_class = true, clean_up_tokenization_spaces = true,
    name_or_path = true, auto_map = true, chat_template = true, chat_template_file = true,
    backend = true, padding_side = true, truncation_side = true, model_input_names = true,
    is_local = true, local_files_only = true, init_inputs = true,
    special_tokens_map_file = true, added_tokens_file = true, tokenizer_file = true,
    vocab_file = true, merges_file = true,
}
local config_behavior_keys = {
    add_prefix_space = true, add_bos_token = true, add_eos_token = true, lowercase = true,
    byte_level = true, do_lower_case = true, strip_accents = true,
    tokenize_chinese_chars = true, never_split = true, max_input_chars_per_word = true,
    do_basic_tokenize = true, errors = true,
}
local named_role_order = {
    bpe = { "unk_token", "bos_token", "eos_token", "pad_token", "sep_token", "cls_token", "mask_token" },
    wordpiece = { "unk_token", "sep_token", "pad_token", "cls_token", "mask_token", "bos_token", "eos_token" },
}
local all_named_roles = { "unk_token", "sep_token", "pad_token", "cls_token", "mask_token", "bos_token", "eos_token" }
local named_role_set = {}
for _, role in ipairs(all_named_roles) do named_role_set[role] = true end

local function copy_spec(spec)
    return {
        content = spec.content, special = spec.special, normalized = spec.normalized,
        lstrip = spec.lstrip, rstrip = spec.rstrip, single_word = spec.single_word,
    }
end

local function specs_equal(left, right)
    return left.content == right.content and left.special == right.special
        and left.normalized == right.normalized and left.lstrip == right.lstrip
        and left.rstrip == right.rstrip and left.single_word == right.single_word
end

local function parse_config_spec(value, label, default_special, default_normalized)
    if type(value) == "string" then
        assert(value ~= "", label .. " must be a non-empty string")
        local special = default_special == true
        local normalized = default_normalized
        if normalized == nil then normalized = not special end
        return {
            content = value, special = special, normalized = normalized,
            lstrip = false, rstrip = false, single_word = false,
        }
    end
    assert(type(value) == "table" and getmetatable(value) == json.object,
        label .. " must be a string or AddedToken object")
    local allowed = {
        content = true, special = true, normalized = true, lstrip = true, rstrip = true,
        single_word = true, __type = true,
    }
    for key in pairs(value) do
        assert(allowed[key], label .. " has unknown AddedToken field: " .. tostring(key))
    end
    if value.__type ~= nil then
        assert(value.__type == "AddedToken", label .. " has invalid __type")
    end
    local content = value.content
    assert(type(content) == "string" and content ~= "", label .. " content must be a non-empty string")
    local function flag(key, fallback)
        local flag_value = value[key]
        if flag_value == nil or flag_value == json.null then return fallback end
        assert(type(flag_value) == "boolean", label .. " " .. key .. " must be a boolean")
        return flag_value
    end
    local special = flag("special", default_special == true)
    local normalized_default = default_normalized
    if normalized_default == nil then normalized_default = not special end
    return {
        content = content, special = special, normalized = flag("normalized", normalized_default),
        lstrip = flag("lstrip", false), rstrip = flag("rstrip", false),
        single_word = flag("single_word", false),
    }
end

local function parse_named_token_value(value, label)
    if value == json.null or value == false then return false end
    return parse_config_spec(value, label, true, false)
end

local function parse_additional_tokens_value(value, label)
    if value == json.null then return {} end
    assert(type(value) == "table" and getmetatable(value) == json.array, label .. " must be an array")
    local result = {}
    for index, item in ipairs(value) do
        result[index] = parse_config_spec(item, label .. "[" .. tostring(index) .. "]", true, false)
    end
    return result
end

local function parse_added_tokens_decoder(value, label)
    if value == nil or value == json.null then return {} end
    assert(type(value) == "table" and getmetatable(value) == json.object, label .. " must be an object")
    local result, seen_ids = {}, {}
    for key, item in pairs(value) do
        assert(type(key) == "string" and key:match("^%d+$"), label .. " keys must be non-negative integer IDs")
        local id = tonumber(key)
        assert(type(id) == "number" and id >= 0 and id < 2^53 and id % 1 == 0,
            label .. " IDs must be exact non-negative integers")
        assert(key == tostring(id), label .. " IDs must not have leading zeros")
        assert(not seen_ids[id], label .. " contains duplicate ID: " .. key)
        seen_ids[id] = true
        local spec = parse_config_spec(item, label .. "[" .. key .. "]", false, true)
        result[#result + 1] = { id = id, spec = spec }
    end
    table.sort(result, function(left, right) return left.id < right.id end)
    return result
end

local function parse_added_tokens_json(value, label)
    assert(getmetatable(value) == json.object, label .. " must contain a JSON object")
    local result, seen_ids = {}, {}
    for token, id in pairs(value) do
        assert(type(token) == "string" and token ~= "", label .. " tokens must be non-empty strings")
        assert(type(id) == "number" and id >= 0 and id < 2^53 and id % 1 == 0,
            label .. " IDs must be exact non-negative integers")
        assert(not seen_ids[id], label .. " contains duplicate ID: " .. tostring(id))
        seen_ids[id] = true
        result[token] = id
    end
    return result
end

local function parse_optional_bool(value, label)
    if value == nil or value == json.null then return nil end
    assert(type(value) == "boolean", label .. " must be a boolean or null")
    return value
end

local function parse_never_split(value, label)
    if value == nil or value == json.null then return nil end
    assert(type(value) == "table" and getmetatable(value) == json.array, label .. " must be an array")
    local result = {}
    for index, token in ipairs(value) do
        assert(type(token) == "string" and token ~= "", label .. " entries must be non-empty strings")
        result[index] = token
    end
    return result
end

local function parse_config_object(value, label, allow_behavior, allow_sentencepiece)
    assert(getmetatable(value) == json.object, label .. " must contain a JSON object")
    for key in pairs(value) do
        local known = named_role_set[key] or config_metadata_keys[key] or key == "additional_special_tokens"
            or key == "extra_special_tokens" or (allow_behavior and (config_behavior_keys[key]
                or key == "added_tokens_decoder"))
            or (allow_sentencepiece and (key == "legacy" or key == "sp_model_kwargs"
                or key == "use_default_system_prompt" or key == "extra_ids"))
        assert(known, "unsupported " .. label .. " option: " .. tostring(key))
    end
    local fields = { named = {}, additional = {}, behavior = {} }
    for _, role in ipairs(all_named_roles) do
        if value[role] ~= nil then
            fields.named[role] = parse_named_token_value(value[role], label .. "." .. role)
        end
    end
    for _, key in ipairs({ "additional_special_tokens", "extra_special_tokens" }) do
        if value[key] ~= nil then
            local items = parse_additional_tokens_value(value[key], label .. "." .. key)
            for _, item in ipairs(items) do fields.additional[#fields.additional + 1] = item end
        end
    end
    if allow_behavior then
        for _, key in ipairs({ "add_prefix_space", "add_bos_token", "add_eos_token", "lowercase", "byte_level",
            "do_lower_case", "strip_accents", "tokenize_chinese_chars" }) do
            if value[key] ~= nil then
                local parsed = parse_optional_bool(value[key], label .. "." .. key)
                if parsed ~= nil then fields.behavior[key] = parsed end
            end
        end
        if value.do_basic_tokenize ~= nil and value.do_basic_tokenize ~= json.null then
            assert(value.do_basic_tokenize == true, label .. ".do_basic_tokenize=false is not supported")
        end
        if value.errors ~= nil and value.errors ~= json.null then
            assert(value.errors == "replace", label .. ".errors must be 'replace'")
        end
        if value.never_split ~= nil then
            fields.behavior.never_split = parse_never_split(value.never_split, label .. ".never_split")
        end
        if value.max_input_chars_per_word ~= nil and value.max_input_chars_per_word ~= json.null then
            local number = value.max_input_chars_per_word
            assert(type(number) == "number" and number >= 1 and number < 2^53 and number % 1 == 0,
                label .. ".max_input_chars_per_word must be a positive exact integer")
            fields.behavior.max_input_chars_per_word = number
        end
        fields.added_decoder = parse_added_tokens_decoder(value.added_tokens_decoder,
            label .. ".added_tokens_decoder")
    end
    return fields
end

local function empty_config_fields()
    return { named = {}, additional = {}, behavior = {}, added_decoder = {} }
end

local function merge_config_fields(config_fields, map_fields)
    local merged = { named = {}, additional = {} }
    for _, role in ipairs(all_named_roles) do
        local first, second = config_fields.named[role], map_fields.named[role]
        if first ~= nil and second ~= nil then
            if first == false or second == false then
                assert(first == false and second == false,
                    "conflicting " .. role .. " definitions in tokenizer_config.json and special_tokens_map.json")
                merged.named[role] = false
            else
                assert(specs_equal(first, second),
                    "conflicting " .. role .. " definitions in tokenizer_config.json and special_tokens_map.json")
                merged.named[role] = first
            end
        elseif first ~= nil then
            merged.named[role] = first
        elseif second ~= nil then
            merged.named[role] = second
        end
    end
    local seen = {}
    local function add_specs(source)
        for _, spec in ipairs(source) do
            local existing = seen[spec.content]
            if existing then
                assert(specs_equal(existing, spec),
                    "conflicting special token definition for " .. spec.content)
            else
                seen[spec.content] = spec
                merged.additional[#merged.additional + 1] = spec
            end
        end
    end
    add_specs(config_fields.additional)
    add_specs(map_fields.additional)
    return merged
end

local function add_special_spec(order, map, spec, label)
    local existing = map[spec.content]
    if existing then
        assert(specs_equal(existing, spec), "conflicting " .. label .. " definition for " .. spec.content)
        return
    end
    map[spec.content] = spec
    order[#order + 1] = spec
end

local function validate_behavior(behavior, kind)
    local allowed
    if kind == "bpe" then
        allowed = {
            add_prefix_space = true, add_bos_token = true, add_eos_token = true,
            lowercase = true, byte_level = true,
        }
    else
        allowed = {
            do_lower_case = true, strip_accents = true, tokenize_chinese_chars = true,
            never_split = true, max_input_chars_per_word = true,
        }
    end
    for key in pairs(behavior) do
        assert(allowed[key], "tokenizer_config.json option is not supported for " .. kind .. ": " .. key)
    end
end

local function collect_texts(texts, label)
    label = label or "BPE training"
    local result = {}
    if type(texts) == "table" then
        local length, count = #texts, 0
        for key in pairs(texts) do
            assert(type(key) == "number" and key >= 1 and key <= length and key % 1 == 0,
                label .. " texts must be a dense array or iterator")
            count = count + 1
        end
        assert(count == length, label .. " texts must be a dense array or iterator")
        for index = 1, length do
            assert(type(texts[index]) == "string", label .. " texts must be strings")
            result[index] = texts[index]
        end
    elseif type(texts) == "function" then
        while true do
            local value = texts()
            if value == nil then break end
            assert(type(value) == "string", label .. " texts must be strings")
            result[#result + 1] = value
        end
    else
        error(label .. " expects an array of strings or an iterator", 2)
    end
    assert(#result > 0, label .. " expects at least one text")
    return result
end

return {
    add_special_spec = add_special_spec,
    all_named_roles = all_named_roles,
    collect_texts = collect_texts,
    config_behavior_keys = config_behavior_keys,
    config_metadata_keys = config_metadata_keys,
    copy_spec = copy_spec,
    decode_json_file = decode_json_file,
    empty_config_fields = empty_config_fields,
    file_exists = file_exists,
    join_path = join_path,
    load_bpe_merges_file = load_bpe_merges_file,
    load_bpe_options = load_bpe_options,
    load_bpe_vocab_file = load_bpe_vocab_file,
    load_wordpiece_vocab_file = load_wordpiece_vocab_file,
    merge_config_fields = merge_config_fields,
    named_role_order = named_role_order,
    named_role_set = named_role_set,
    parse_added_tokens_decoder = parse_added_tokens_decoder,
    parse_added_tokens_json = parse_added_tokens_json,
    parse_additional_tokens_value = parse_additional_tokens_value,
    parse_bpe_merges_text = parse_bpe_merges_text,
    parse_config_object = parse_config_object,
    parse_config_spec = parse_config_spec,
    parse_named_token_value = parse_named_token_value,
    parse_never_split = parse_never_split,
    parse_optional_bool = parse_optional_bool,
    read_optional_json = read_optional_json,
    read_text = read_text,
    specs_equal = specs_equal,
    split_text_lines = split_text_lines,
    strip_utf8_bom = strip_utf8_bom,
    try_read_text = try_read_text,
    validate_behavior = validate_behavior,
}
