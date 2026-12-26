-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local text = require("snowmoon.data.tokenizer.text")
local common = require("snowmoon.data.tokenizer.common")

local build_literal_entries = common.build_literal_entries
local build_vocab = common.build_vocab
local build_wordpiece_view = common.build_wordpiece_view
local check_options = common.check_options
local normalize_id_input = common.normalize_id_input
local normalize_id_batch = common.normalize_id_batch
local copy_added_tokens = common.copy_added_tokens
local copy_strings = common.copy_strings
local default = common.default
local encode_batch_dispatch = common.encode_batch_dispatch
local normalize_wordpiece_literal = common.normalize_wordpiece_literal
local optional = common.optional
local parse_added_tokens = common.parse_added_tokens
local prepare_literal_entries = common.prepare_literal_entries
local split_added_tokens = common.split_added_tokens
local is_chinese_char = text.is_chinese_char
local is_control = text.is_control
local is_punctuation = text.is_punctuation
local is_whitespace = text.is_whitespace
local strip_accents = text.strip_accents
local utf8_decode = text.utf8_decode
local utf8_lower = text.utf8_lower

local methods_wordpiece = {}

local function clean_bert_text(text)
    local parts = {}
    for _, char in ipairs(utf8_decode(text)) do
        if not char.invalid and char.cp ~= 0 and char.cp ~= 0xFFFD and not is_control(char.cp) then
            parts[#parts + 1] = is_whitespace(char.cp) and " " or char.text
        end
    end
    return table.concat(parts)
end

local function add_chinese_spaces(text)
    local parts = {}
    for _, char in ipairs(utf8_decode(text)) do
        if is_chinese_char(char.cp) then
            parts[#parts + 1] = " "
            parts[#parts + 1] = char.text
            parts[#parts + 1] = " "
        else
            parts[#parts + 1] = char.text
        end
    end
    return table.concat(parts)
end

local function split_on_punctuation(token)
    local output, current = {}, {}
    for _, char in ipairs(utf8_decode(token)) do
        if is_punctuation(char.cp) then
            if #current > 0 then output[#output + 1] = table.concat(current); current = {} end
            output[#output + 1] = char.text
        else
            current[#current + 1] = char.text
        end
    end
    if #current > 0 then output[#output + 1] = table.concat(current) end
    return output
end

local function basic_wordpiece_words(text, do_lower_case, strip_accents_value, tokenize_chinese, never_set)
    local cleaned = clean_bert_text(text)
    if tokenize_chinese then cleaned = add_chinese_spaces(cleaned) end
    local result = {}
    for token in cleaned:gmatch("%S+") do
        if never_set ~= nil and never_set[token] then
            result[#result + 1] = { literal = token }
        else
            if do_lower_case then
                token = utf8_lower(token)
                if strip_accents_value then token = strip_accents(token) end
            elseif strip_accents_value then
                token = strip_accents(token)
            end
            for _, piece in ipairs(split_on_punctuation(token)) do
                result[#result + 1] = { word = piece }
            end
        end
    end
    return result
end

local function trim_ascii(text) return (text:gsub("^%s+", ""):gsub("%s+$", "")) end

local function new_wordpiece(options)
    if type(options) == "table" and options.kind == "WordPiece" and options.format == 1 then
        options = {
            vocab = options.tokens, do_lower_case = options.do_lower_case, strip_accents = options.strip_accents,
            tokenize_chinese_chars = options.tokenize_chinese_chars, never_split = options.never_split,
            max_input_chars_per_word = options.max_input_chars_per_word, unk_token = options.unk_token,
            sep_token = options.sep_token, pad_token = options.pad_token, cls_token = options.cls_token,
            mask_token = options.mask_token, bos_token = options.bos_token, eos_token = options.eos_token,
            special_tokens = options.special_tokens, added_tokens = options.added_tokens,
        }
    end
    options = check_options(options, {
        vocab = true, do_lower_case = true, strip_accents = true, tokenize_chinese_chars = true,
        never_split = true, max_input_chars_per_word = true, unk_token = true, sep_token = true,
        pad_token = true, cls_token = true, mask_token = true, bos_token = true, eos_token = true,
        special_tokens = true, added_tokens = true,
    }, "WordPiece")
    assert(options.vocab ~= nil, "WordPiece requires a vocab")
    local added_tokens = parse_added_tokens(options.added_tokens, "WordPiece")
    local tokens, map = build_vocab(options.vocab, options.special_tokens, added_tokens, "WordPiece")
    local do_lower_case = default(options.do_lower_case, true)
    assert(type(do_lower_case) == "boolean", "WordPiece do_lower_case must be a boolean")
    local strip = default(options.strip_accents, do_lower_case)
    assert(type(strip) == "boolean", "WordPiece strip_accents must be a boolean")
    local chinese = default(options.tokenize_chinese_chars, true)
    assert(type(chinese) == "boolean", "WordPiece tokenize_chinese_chars must be a boolean")
    local max_chars = options.max_input_chars_per_word == nil and 100 or options.max_input_chars_per_word
    assert(type(max_chars) == "number" and max_chars >= 1 and max_chars < 2^53 and max_chars % 1 == 0,
        "WordPiece max_input_chars_per_word must be a positive exact integer")
    local never_split = options.never_split == nil and {} or options.never_split
    assert(type(never_split) == "table", "WordPiece never_split must be an array")
    for index = 1, #never_split do
        assert(type(never_split[index]) == "string" and never_split[index] ~= "",
            "WordPiece never_split entries must be non-empty strings")
    end
    local unk_token = optional(options.unk_token, "[UNK]")
    local sep_token = optional(options.sep_token, "[SEP]")
    local pad_token = optional(options.pad_token, "[PAD]")
    local cls_token = optional(options.cls_token, "[CLS]")
    local mask_token = optional(options.mask_token, "[MASK]")
    local bos_token, eos_token = optional(options.bos_token, nil), optional(options.eos_token, nil)
    for _, pair in ipairs({ { unk_token, "unk_token" }, { sep_token, "sep_token" }, { pad_token, "pad_token" },
        { cls_token, "cls_token" }, { mask_token, "mask_token" }, { bos_token, "bos_token" }, { eos_token, "eos_token" } }) do
        local value, label = pair[1], pair[2]
        assert(value == nil or (type(value) == "string" and value ~= ""),
            "WordPiece " .. label .. " must be a string or nil")
    end
    local special_set = {}
    if options.special_tokens ~= nil then
        for _, token in ipairs(options.special_tokens) do special_set[token] = true end
    end
    for _, token in ipairs({ unk_token, sep_token, pad_token, cls_token, mask_token, bos_token, eos_token }) do
        if token and map[token] then special_set[token] = true end
    end
    for _, entry in ipairs(added_tokens) do
        if entry.special then special_set[entry.content] = true end
    end
    for _, entry in ipairs(added_tokens) do
        if special_set[entry.content] and not entry.special then
            error("WordPiece added token is already special: " .. entry.content .. "; set special=true", 2)
        end
    end
    local never_set, never_entries = {}, {}
    for _, token in ipairs(never_split) do
        if not never_set[token] then
            never_set[token] = true
            never_entries[#never_entries + 1] = {
                content = token, special = false, normalized = false,
                lstrip = false, rstrip = false, single_word = false,
            }
        end
    end
    local normalizer = {
        literal = function(value) return normalize_wordpiece_literal(value, do_lower_case, strip, chinese) end,
        view = function(value) return build_wordpiece_view(value, do_lower_case, strip, chinese) end,
    }
    local literal_entries = build_literal_entries(added_tokens, special_set, never_entries)
    prepare_literal_entries(literal_entries, normalizer)
    local self = {
        _kind = "WordPiece", _vocab = tokens, _token_to_id = map, _do_lower_case = do_lower_case,
        _strip_accents = strip, _tokenize_chinese = chinese, _max_chars = max_chars,
        _never_split = copy_strings(never_split), _never_set = never_set,
        _special_set = special_set, _added = added_tokens,
        _literal_entries = literal_entries, _normalizer = normalizer,
        _unk_token = unk_token, _unk_id = unk_token and map[unk_token] or nil,
        _sep_token = sep_token, _sep_id = sep_token and map[sep_token] or nil,
        _pad_token = pad_token, _pad_id = pad_token and map[pad_token] or nil,
        _cls_token = cls_token, _cls_id = cls_token and map[cls_token] or nil,
        _mask_token = mask_token, _mask_id = mask_token and map[mask_token] or nil,
        _bos_token = bos_token, _bos_id = bos_token and map[bos_token] or nil,
        _eos_token = eos_token, _eos_id = eos_token and map[eos_token] or nil,
    }
    return setmetatable(self, { __index = methods_wordpiece })
end

local function wordpiece_tokenize_word(self, token)
    local chars = utf8_decode(token)
    if #chars > self._max_chars then return { self._unk_token } end
    local pieces, start = {}, 1
    while start <= #chars do
        local chosen, next_start
        for finish = #chars, start, -1 do
            local substring = token:sub(chars[start].start, chars[finish].stop)
            if start > 1 then substring = "##" .. substring end
            if self._token_to_id[substring] ~= nil then chosen, next_start = substring, finish + 1; break end
        end
        if chosen == nil then return { self._unk_token } end
        pieces[#pieces + 1] = chosen
        start = next_start
    end
    return pieces
end

local function basic_wordpiece_tokens(self, text)
    local result = {}
    for _, item in ipairs(basic_wordpiece_words(text, self._do_lower_case, self._strip_accents,
        self._tokenize_chinese, self._never_set)) do
        if item.literal then
            result[#result + 1] = item.literal
        else
            for _, wordpiece in ipairs(wordpiece_tokenize_word(self, item.word)) do
                result[#result + 1] = wordpiece
            end
        end
    end
    return result
end

function methods_wordpiece:normalize(text)
    assert(type(text) == "string", "WordPiece normalize expects a string")
    return self._normalizer.literal(text)
end

function methods_wordpiece:tokenize(text)
    assert(type(text) == "string", "WordPiece tokenize expects a string")
    local tokens = {}
    for _, segment in ipairs(split_added_tokens(text, self._literal_entries, self._normalizer)) do
        if segment.literal then tokens[#tokens + 1] = segment.literal
        elseif segment.text ~= "" then
            for _, token in ipairs(basic_wordpiece_tokens(self, segment.text)) do tokens[#tokens + 1] = token end
        end
    end
    return tokens
end

function methods_wordpiece:token_to_id(token)
    assert(type(token) == "string", "token_to_id expects a string")
    local id = self._token_to_id[token]
    assert(id ~= nil, "token is not in vocabulary: " .. token)
    return id
end

function methods_wordpiece:id_to_token(id)
    assert(type(id) == "number" and id >= 1 and id <= #self._vocab and id % 1 == 0, "token id is out of range")
    return self._vocab[id]
end

function methods_wordpiece:vocab_size() return #self._vocab end

function methods_wordpiece:get_vocab()
    local result = {}
    for index, token in ipairs(self._vocab) do result[token] = index end
    return result
end

function methods_wordpiece:tokenize_batch(texts)
    assert(type(texts) == "table", "WordPiece tokenize_batch expects a text array")
    local result = {}
    for index = 1, #texts do
        assert(type(texts[index]) == "string", "WordPiece tokenize_batch texts must be strings")
        result[index] = self:tokenize(texts[index])
    end
    return result
end

function methods_wordpiece:convert_tokens_to_ids(tokens)
    assert(type(tokens) == "table", "convert_tokens_to_ids expects a token array")
    local ids = {}
    for index = 1, #tokens do
        local token = tokens[index]
        assert(type(token) == "string", "convert_tokens_to_ids expects token strings")
        local id = self._token_to_id[token]
        if id == nil then
            assert(self._unk_id ~= nil,
                "token is not in vocabulary and unk_token is missing: " .. token)
            id = self._unk_id
        end
        ids[index] = id
    end
    return ids
end

function methods_wordpiece:convert_ids_to_tokens(ids)
    ids = normalize_id_input(ids, "convert_ids_to_tokens")
    local tokens = {}
    for index = 1, #ids do tokens[index] = self:id_to_token(ids[index]) end
    return tokens
end

function methods_wordpiece:encode(text, options)
    assert(type(text) == "string", "WordPiece encode expects a string")
    options = check_options(options, { add_special_tokens = true, max_length = true, truncation = true }, "WordPiece encode")
    local add_special = options.add_special_tokens ~= false
    local ids = self:convert_tokens_to_ids(self:tokenize(text))
    if add_special then
        assert(self._cls_id ~= nil, "WordPiece cls_token is not in vocabulary")
        assert(self._sep_id ~= nil, "WordPiece sep_token is not in vocabulary")
    end
    if options.max_length ~= nil then
        assert(type(options.max_length) == "number" and options.max_length >= 1 and options.max_length < 2^53
            and options.max_length % 1 == 0, "WordPiece encode max_length must be a positive exact integer")
        assert(options.truncation == nil or type(options.truncation) == "boolean",
            "WordPiece encode truncation must be a boolean")
        if options.truncation ~= false then
            local limit = options.max_length - (add_special and 2 or 0)
            assert(limit >= 0, "WordPiece encode max_length is smaller than the added special tokens")
            if #ids > limit then
                local truncated = {}
                for index = 1, limit do truncated[index] = ids[index] end
                ids = truncated
            end
        end
    end
    if not add_special then return ids end
    local output = { self._cls_id }
    for _, id in ipairs(ids) do output[#output + 1] = id end
    output[#output + 1] = self._sep_id
    return output
end

function methods_wordpiece:encode_batch(texts, options)
    return encode_batch_dispatch(self, texts, options, "WordPiece")
end

function methods_wordpiece:decode(ids, options)
    ids = normalize_id_input(ids, "WordPiece decode")
    options = check_options(options, { skip_special_tokens = true }, "WordPiece decode")
    assert(options.skip_special_tokens == nil or type(options.skip_special_tokens) == "boolean",
        "WordPiece decode skip_special_tokens must be a boolean")
    local skip, tokens = options.skip_special_tokens == true, {}
    for index = 1, #ids do
        local token = self:id_to_token(ids[index])
        if not (skip and self._special_set[token]) then tokens[#tokens + 1] = token end
    end
    local text = table.concat(tokens, " "):gsub(" ##", "")
    return trim_ascii(text)
end

function methods_wordpiece:decode_batch(id_lists, options)
    id_lists = normalize_id_batch(id_lists, "WordPiece decode_batch")
    local result = {}
    for index = 1, #id_lists do result[index] = self:decode(id_lists[index], options) end
    return result
end

methods_wordpiece.batch_decode = methods_wordpiece.decode_batch

function methods_wordpiece:state_dict()
    local special_tokens = {}
    for token, value in pairs(self._special_set) do
        if value then special_tokens[#special_tokens + 1] = token end
    end
    table.sort(special_tokens)
    return {
        kind = "WordPiece", format = 1, tokens = copy_strings(self._vocab),
        do_lower_case = self._do_lower_case, strip_accents = self._strip_accents,
        tokenize_chinese_chars = self._tokenize_chinese, never_split = copy_strings(self._never_split),
        max_input_chars_per_word = self._max_chars, unk_token = self._unk_token or false,
        sep_token = self._sep_token or false, pad_token = self._pad_token or false,
        cls_token = self._cls_token or false, mask_token = self._mask_token or false,
        bos_token = self._bos_token or false, eos_token = self._eos_token or false,
        special_tokens = special_tokens, added_tokens = copy_added_tokens(self._added),
    }
end

function methods_wordpiece:prepare_load_state_dict(saved)
    assert(type(saved) == "table" and saved.kind == "WordPiece" and saved.format == 1,
        "invalid WordPiece tokenizer state")
    local restored = new_wordpiece({
        vocab = saved.tokens, do_lower_case = saved.do_lower_case, strip_accents = saved.strip_accents,
        tokenize_chinese_chars = saved.tokenize_chinese_chars, never_split = saved.never_split,
        max_input_chars_per_word = saved.max_input_chars_per_word, unk_token = saved.unk_token,
        sep_token = saved.sep_token, pad_token = saved.pad_token, cls_token = saved.cls_token,
        mask_token = saved.mask_token, bos_token = saved.bos_token, eos_token = saved.eos_token,
        special_tokens = saved.special_tokens, added_tokens = saved.added_tokens,
    })
    return function()
        for key in pairs(self) do self[key] = nil end
        for key, value in pairs(restored) do rawset(self, key, value) end
    end
end

function methods_wordpiece:load_state_dict(saved)
    self:prepare_load_state_dict(saved)()
    return self
end

local function WordPiece(options) return new_wordpiece(options) end

return {
    WordPiece = WordPiece,
    add_chinese_spaces = add_chinese_spaces,
    basic_wordpiece_tokens = basic_wordpiece_tokens,
    basic_wordpiece_words = basic_wordpiece_words,
    clean_bert_text = clean_bert_text,
    methods_wordpiece = methods_wordpiece,
    new_wordpiece = new_wordpiece,
    split_on_punctuation = split_on_punctuation,
    trim_ascii = trim_ascii,
    wordpiece_tokenize_word = wordpiece_tokenize_word,
}
