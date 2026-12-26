-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local text = require("snowmoon.data.tokenizer.text")
local common = require("snowmoon.data.tokenizer.common")
local cp_to_byte = text.cp_to_byte

local build_literal_entries = common.build_literal_entries
local build_vocab = common.build_vocab
local check_options = common.check_options
local normalize_id_input = common.normalize_id_input
local normalize_id_batch = common.normalize_id_batch
local copy_added_tokens = common.copy_added_tokens
local copy_pairs = common.copy_pairs
local copy_strings = common.copy_strings
local default = common.default
local encode_batch_dispatch = common.encode_batch_dispatch
local parse_added_tokens = common.parse_added_tokens
local prepare_literal_entries = common.prepare_literal_entries
local split_added_tokens = common.split_added_tokens
local build_byte_tables = text.build_byte_tables
local byte_level_symbols = text.byte_level_symbols
local is_whitespace = text.is_whitespace
local normalize_bytes = text.normalize_bytes
local pretokenize_chunks = text.pretokenize_chunks
local utf8_char_symbols = text.utf8_char_symbols
local utf8_decode = text.utf8_decode
local utf8_lower = text.utf8_lower

local methods_bpe = {}

local function symbol_sequence_key(symbols)
    local parts = {}
    for index, symbol in ipairs(symbols) do parts[#parts + 1] = #symbol .. ":" .. symbol end
    return table.concat(parts)
end

local function new_bpe(options)
    if type(options) == "table" and options.kind == "BPE" and options.format == 1 then
        options = {
            vocab = options.tokens, merges = options.merges, byte_level = options.byte_level,
            lowercase = options.lowercase, add_prefix_space = options.add_prefix_space,
            add_bos_token = options.add_bos_token, add_eos_token = options.add_eos_token,
            unk_token = options.unk_token, bos_token = options.bos_token, eos_token = options.eos_token,
            special_tokens = options.special_tokens, added_tokens = options.added_tokens,
        }
    end
    options = check_options(options, {
        vocab = true, merges = true, byte_level = true, lowercase = true, add_prefix_space = true,
        add_bos_token = true, add_eos_token = true, unk_token = true, bos_token = true, eos_token = true,
        special_tokens = true, added_tokens = true,
    }, "BPE")
    assert(options.vocab ~= nil, "BPE requires a vocab")
    local added_tokens = parse_added_tokens(options.added_tokens, "BPE")
    local tokens, map = build_vocab(options.vocab, options.special_tokens, added_tokens, "BPE")
    local byte_level = default(options.byte_level, true)
    local lowercase = default(options.lowercase, false)
    local add_prefix_space = default(options.add_prefix_space, false)
    local add_bos_token = default(options.add_bos_token, false)
    local add_eos_token = default(options.add_eos_token, false)
    assert(type(byte_level) == "boolean", "BPE byte_level must be a boolean")
    assert(type(lowercase) == "boolean", "BPE lowercase must be a boolean")
    assert(type(add_prefix_space) == "boolean", "BPE add_prefix_space must be a boolean")
    assert(type(add_bos_token) == "boolean", "BPE add_bos_token must be a boolean")
    assert(type(add_eos_token) == "boolean", "BPE add_eos_token must be a boolean")
    local unk_token = options.unk_token == nil and "<|endoftext|>" or options.unk_token
    local bos_token = options.bos_token == nil and "<|endoftext|>" or options.bos_token
    local eos_token = options.eos_token == nil and "<|endoftext|>" or options.eos_token
    for value, label in pairs({ [unk_token] = "unk_token", [bos_token] = "bos_token", [eos_token] = "eos_token" }) do
        if value ~= false and value ~= nil then
            assert(type(value) == "string" and value ~= "", "BPE " .. label .. " must be a string or nil")
        end
    end
    local merges_input = options.merges == nil and {} or options.merges
    assert(type(merges_input) == "table", "BPE merges must be a table")
    local merges, rank = {}, {}
    for spec_index = 1, #merges_input do
        local spec, first, second = merges_input[spec_index]
        if type(spec) == "string" then
            local found = spec:find(" ", 1, true)
            assert(found, "BPE merge strings must contain two tokens")
            first, second = spec:sub(1, found - 1), spec:sub(found + 1)
        elseif type(spec) == "table" then
            assert(#spec == 2, "BPE merge pairs must contain two tokens")
            first, second = spec[1], spec[2]
        end
        assert(type(first) == "string" and first ~= "" and type(second) == "string" and second ~= "",
            "BPE merges must contain two non-empty token strings")
        assert(map[first], "BPE merge references a token missing from vocab: " .. first)
        assert(map[second], "BPE merge references a token missing from vocab: " .. second)
        assert(map[first .. second], "BPE merge result is missing from vocab: " .. first .. second)
        rank[first] = rank[first] or {}
        assert(rank[first][second] == nil, "BPE merges contain a duplicate pair")
        rank[first][second] = spec_index
        merges[spec_index] = { first, second }
    end
    local special_set = {}
    if options.special_tokens ~= nil then
        for _, token in ipairs(options.special_tokens) do special_set[token] = true end
    end
    local unk_id, bos_id, eos_id = unk_token and map[unk_token] or nil, bos_token and map[bos_token] or nil,
        eos_token and map[eos_token] or nil
    if unk_id then special_set[unk_token] = true end
    if bos_id then special_set[bos_token] = true end
    if eos_id then special_set[eos_token] = true end
    if add_bos_token then assert(bos_id, "BPE add_bos_token requires bos_token in vocab") end
    if add_eos_token then assert(eos_id, "BPE add_eos_token requires eos_token in vocab") end
    for _, entry in ipairs(added_tokens) do
        if entry.special then special_set[entry.content] = true end
    end
    for _, entry in ipairs(added_tokens) do
        if special_set[entry.content] and not entry.special then
            error("BPE added token is already special: " .. entry.content .. "; set special=true", 2)
        end
    end
    local normalizer = lowercase and {
        literal = function(value) return utf8_lower(value) end,
        view = function(value) return { text = utf8_lower(value), identity = true } end,
    } or nil
    local literal_entries = build_literal_entries(added_tokens, special_set, nil)
    prepare_literal_entries(literal_entries, normalizer)
    local literal_set = {}
    for _, entry in ipairs(literal_entries) do literal_set[entry.content] = true end
    if byte_level then build_byte_tables() end
    return setmetatable({
        _kind = "BPE", _vocab = tokens, _token_to_id = map, _merges = merges, _rank = rank,
        _byte_level = byte_level, _lowercase = lowercase, _add_prefix_space = add_prefix_space,
        _add_bos_token = add_bos_token, _add_eos_token = add_eos_token,
        _unk_token = unk_token, _unk_id = unk_id, _bos_token = bos_token, _bos_id = bos_id,
        _eos_token = eos_token, _eos_id = eos_id, _special_set = special_set,
        _added = added_tokens, _literal_entries = literal_entries, _literal_set = literal_set,
        _normalizer = normalizer, _cache = {},
    }, { __index = methods_bpe })
end

local function merge_symbols(symbols, rank)
    if #symbols <= 1 then return symbols end
    while #symbols > 1 do
        local best_rank, best_first, best_second
        for index = 1, #symbols - 1 do
            local first, second = symbols[index], symbols[index + 1]
            local row = rank[first]
            local value = row and row[second]
            if value and (best_rank == nil or value < best_rank) then
                best_rank, best_first, best_second = value, first, second
            end
        end
        if best_first == nil then break end
        local merged, cursor = {}, 1
        while cursor <= #symbols do
            if cursor < #symbols and symbols[cursor] == best_first and symbols[cursor + 1] == best_second then
                merged[#merged + 1] = best_first .. best_second
                cursor = cursor + 2
            else
                merged[#merged + 1] = symbols[cursor]
                cursor = cursor + 1
            end
        end
        symbols = merged
    end
    return symbols
end

function methods_bpe:normalize(text)
    assert(type(text) == "string", "BPE normalize expects a string")
    return self._normalizer and self._normalizer.literal(text) or text
end

function methods_bpe:tokenize(text)
    assert(type(text) == "string", "BPE tokenize expects a string")
    local tokens, first_segment = {}, true
    for _, segment in ipairs(split_added_tokens(text, self._literal_entries, self._normalizer)) do
        if segment.literal then
            tokens[#tokens + 1] = segment.literal
            first_segment = false
        elseif segment.text ~= "" then
            local source = segment.text
            if self._add_prefix_space and first_segment and not is_whitespace(source:byte(1)) then
                source = " " .. source
            end
            if self._lowercase then source = utf8_lower(source) end
            for _, chunk in ipairs(pretokenize_chunks(source, { add_prefix_space = false })) do
                local merged = self._cache[chunk]
                if not merged then
                    local symbols = self._byte_level and byte_level_symbols(chunk) or utf8_char_symbols(chunk)
                    merged = merge_symbols(symbols, self._rank)
                    self._cache[chunk] = merged
                end
                for _, symbol in ipairs(merged) do tokens[#tokens + 1] = symbol end
            end
            first_segment = false
        end
    end
    return tokens
end

function methods_bpe:token_to_id(token)
    assert(type(token) == "string", "token_to_id expects a string")
    local id = self._token_to_id[token]
    assert(id ~= nil, "token is not in vocabulary: " .. token)
    return id
end

function methods_bpe:id_to_token(id)
    assert(type(id) == "number" and id >= 1 and id <= #self._vocab and id % 1 == 0, "token id is out of range")
    return self._vocab[id]
end

function methods_bpe:vocab_size() return #self._vocab end

function methods_bpe:get_vocab()
    local result = {}
    for index, token in ipairs(self._vocab) do result[token] = index end
    return result
end

function methods_bpe:tokenize_batch(texts)
    assert(type(texts) == "table", "BPE tokenize_batch expects a text array")
    local result = {}
    for index = 1, #texts do
        assert(type(texts[index]) == "string", "BPE tokenize_batch texts must be strings")
        result[index] = self:tokenize(texts[index])
    end
    return result
end

function methods_bpe:convert_tokens_to_ids(tokens)
    assert(type(tokens) == "table", "convert_tokens_to_ids expects a token array")
    local ids = {}
    for index = 1, #tokens do
        local token = tokens[index]
        assert(type(token) == "string", "convert_tokens_to_ids expects token strings")
        local id = self._token_to_id[token]
        if id == nil then
            assert(self._unk_id ~= nil, "token is not in vocabulary and unk_token is missing: " .. token)
            id = self._unk_id
        end
        ids[index] = id
    end
    return ids
end

function methods_bpe:convert_ids_to_tokens(ids)
    ids = normalize_id_input(ids, "convert_ids_to_tokens")
    local tokens = {}
    for index = 1, #ids do tokens[index] = self:id_to_token(ids[index]) end
    return tokens
end

function methods_bpe:encode(text, options)
    assert(type(text) == "string", "BPE encode expects a string")
    options = check_options(options, { add_special_tokens = true, max_length = true, truncation = true }, "BPE encode")
    local add_special = options.add_special_tokens ~= false
    local raw = self:convert_tokens_to_ids(self:tokenize(text))
    local bos_id = add_special and self._add_bos_token and self._bos_id or nil
    local eos_id = add_special and self._add_eos_token and self._eos_id or nil
    if options.max_length ~= nil then
        assert(type(options.max_length) == "number" and options.max_length >= 1 and options.max_length < 2^53
            and options.max_length % 1 == 0, "BPE encode max_length must be a positive exact integer")
        assert(options.truncation == nil or type(options.truncation) == "boolean",
            "BPE encode truncation must be a boolean")
        if options.truncation ~= false then
            local limit = options.max_length - (bos_id and 1 or 0) - (eos_id and 1 or 0)
            assert(limit >= 0, "BPE encode max_length is smaller than the added special tokens")
            if #raw > limit then
                local truncated = {}
                for index = 1, limit do truncated[index] = raw[index] end
                raw = truncated
            end
        end
    end
    local output = {}
    if bos_id then output[#output + 1] = bos_id end
    for _, id in ipairs(raw) do output[#output + 1] = id end
    if eos_id then output[#output + 1] = eos_id end
    return output
end

function methods_bpe:encode_batch(texts, options)
    return encode_batch_dispatch(self, texts, options, "BPE")
end

function methods_bpe:decode(ids, options)
    ids = normalize_id_input(ids, "BPE decode")
    options = check_options(options, { skip_special_tokens = true }, "BPE decode")
    assert(options.skip_special_tokens == nil or type(options.skip_special_tokens) == "boolean",
        "BPE decode skip_special_tokens must be a boolean")
    local skip = options.skip_special_tokens == true
    if self._byte_level then
        local raw = {}
        for index = 1, #ids do
            local token = self:id_to_token(ids[index])
            if not (skip and self._special_set[token]) then
                if self._literal_set[token] then
                    raw[#raw + 1] = token
                else
                    for _, char in ipairs(utf8_decode(token)) do
                        local byte = cp_to_byte[char.cp]
                        assert(byte ~= nil, "invalid byte-level BPE token: " .. token)
                        raw[#raw + 1] = string.char(byte)
                    end
                end
            end
        end
        return normalize_bytes(table.concat(raw))
    end
    local parts = {}
    for index = 1, #ids do
        local token = self:id_to_token(ids[index])
        if not (skip and self._special_set[token]) then parts[#parts + 1] = token end
    end
    return table.concat(parts)
end

function methods_bpe:decode_batch(id_lists, options)
    id_lists = normalize_id_batch(id_lists, "BPE decode_batch")
    local result = {}
    for index = 1, #id_lists do result[index] = self:decode(id_lists[index], options) end
    return result
end

methods_bpe.batch_decode = methods_bpe.decode_batch

function methods_bpe:state_dict()
    local special_tokens = {}
    for token in pairs(self._special_set) do special_tokens[#special_tokens + 1] = token end
    table.sort(special_tokens)
    return {
        kind = "BPE", format = 1, tokens = copy_strings(self._vocab), merges = copy_pairs(self._merges),
        byte_level = self._byte_level, lowercase = self._lowercase, add_prefix_space = self._add_prefix_space,
        add_bos_token = self._add_bos_token, add_eos_token = self._add_eos_token,
        unk_token = self._unk_token, bos_token = self._bos_token, eos_token = self._eos_token,
        special_tokens = special_tokens, added_tokens = copy_added_tokens(self._added),
    }
end

function methods_bpe:prepare_load_state_dict(saved)
    assert(type(saved) == "table" and saved.kind == "BPE" and saved.format == 1, "invalid BPE tokenizer state")
    local restored = new_bpe({
        vocab = saved.tokens, merges = saved.merges, byte_level = saved.byte_level, lowercase = saved.lowercase,
        add_prefix_space = saved.add_prefix_space, add_bos_token = saved.add_bos_token,
        add_eos_token = saved.add_eos_token, unk_token = saved.unk_token, bos_token = saved.bos_token,
        eos_token = saved.eos_token, special_tokens = saved.special_tokens,
        added_tokens = saved.added_tokens,
    })
    return function()
        for key in pairs(self) do self[key] = nil end
        for key, value in pairs(restored) do rawset(self, key, value) end
    end
end

function methods_bpe:load_state_dict(saved)
    self:prepare_load_state_dict(saved)()
    return self
end

local function BPE(options) return new_bpe(options) end

return {
    BPE = BPE,
    merge_symbols = merge_symbols,
    methods_bpe = methods_bpe,
    new_bpe = new_bpe,
    symbol_sequence_key = symbol_sequence_key,
}
