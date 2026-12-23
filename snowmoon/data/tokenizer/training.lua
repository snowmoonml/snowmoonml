-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local text = require("snowmoon.data.tokenizer.text")
local common = require("snowmoon.data.tokenizer.common")
local byte_to_char = text.byte_to_char
local files = require("snowmoon.data.tokenizer.files")
local bpe = require("snowmoon.data.tokenizer.bpe")
local wordpiece = require("snowmoon.data.tokenizer.wordpiece")

local BPE = bpe.BPE
local new_bpe = bpe.new_bpe
local symbol_sequence_key = bpe.symbol_sequence_key
local check_options = common.check_options
local default = common.default
local optional = common.optional
local split_added_tokens = common.split_added_tokens
local collect_texts = files.collect_texts
local build_byte_tables = text.build_byte_tables
local byte_level_symbols = text.byte_level_symbols
local pretokenize_chunks = text.pretokenize_chunks
local strip_accents = text.strip_accents
local utf8_char_symbols = text.utf8_char_symbols
local utf8_decode = text.utf8_decode
local utf8_lower = text.utf8_lower
local WordPiece = wordpiece.WordPiece
local basic_wordpiece_words = wordpiece.basic_wordpiece_words
local new_wordpiece = wordpiece.new_wordpiece

local function train_bpe(texts, options)
    options = check_options(options, {
        vocab_size = true, min_frequency = true, special_tokens = true, byte_level = true, lowercase = true,
        add_prefix_space = true, add_bos_token = true, add_eos_token = true, unk_token = true, bos_token = true,
        eos_token = true,
    }, "train_bpe")
    local vocab_size, min_frequency = options.vocab_size, options.min_frequency == nil and 2 or options.min_frequency
    assert(type(vocab_size) == "number" and vocab_size >= 1 and vocab_size < 2^53 and vocab_size % 1 == 0,
        "BPE training vocab_size must be a positive exact integer")
    assert(type(min_frequency) == "number" and min_frequency >= 1 and min_frequency < 2^53
        and min_frequency % 1 == 0, "BPE training min_frequency must be a positive exact integer")
    local byte_level = default(options.byte_level, true)
    local lowercase = default(options.lowercase, false)
    local add_prefix_space = default(options.add_prefix_space, false)
    assert(type(byte_level) == "boolean", "BPE training byte_level must be a boolean")
    assert(type(lowercase) == "boolean", "BPE training lowercase must be a boolean")
    assert(type(add_prefix_space) == "boolean", "BPE training add_prefix_space must be a boolean")
    local specials, special_set = {}, {}
    if options.special_tokens ~= nil then
        assert(type(options.special_tokens) == "table", "BPE training special_tokens must be a table")
        for index = 1, #options.special_tokens do
            local token = options.special_tokens[index]
            assert(type(token) == "string" and token ~= "", "BPE training special tokens must be non-empty strings")
            if not special_set[token] then
                special_set[token] = true
                specials[#specials + 1] = token
            end
        end
    end
    local corpus = collect_texts(texts)
    local words, word_map = {}, {}
    for _, text in ipairs(corpus) do
        local source = lowercase and utf8_lower(text) or text
        for _, chunk in ipairs(pretokenize_chunks(source, { add_prefix_space = add_prefix_space })) do
            local symbols = byte_level and byte_level_symbols(chunk) or utf8_char_symbols(chunk)
            if #symbols > 0 then
                local key = symbol_sequence_key(symbols)
                local record = word_map[key]
                if record then record.count = record.count + 1
                else
                    record = { symbols = symbols, count = 1 }
                    word_map[key] = record
                    words[#words + 1] = record
                end
            end
        end
    end
    local vocab, vocab_set = {}, {}
    for _, token in ipairs(specials) do
        if not vocab_set[token] then vocab[#vocab + 1] = token; vocab_set[token] = true end
    end
    local base = {}
    if byte_level then
        build_byte_tables()
        for byte = 0, 255 do base[#base + 1] = byte_to_char[byte] end
    else
        local seen = {}
        for _, record in ipairs(words) do
            for _, symbol in ipairs(record.symbols) do seen[symbol] = true end
        end
        for symbol in pairs(seen) do base[#base + 1] = symbol end
        table.sort(base)
    end
    for _, symbol in ipairs(base) do
        if not vocab_set[symbol] then vocab[#vocab + 1] = symbol; vocab_set[symbol] = true end
    end
    assert(#vocab <= vocab_size,
        ("BPE training vocab_size %d is smaller than the base vocabulary %d"):format(vocab_size, #vocab))
    local merges = {}
    while #vocab < vocab_size do
        local counts = {}
        for _, record in ipairs(words) do
            local symbols = record.symbols
            for index = 1, #symbols - 1 do
                local first, second = symbols[index], symbols[index + 1]
                local row = counts[first]
                if not row then row = {}; counts[first] = row end
                row[second] = (row[second] or 0) + record.count
            end
        end
        local best_first, best_second, best_count
        for first, row in pairs(counts) do
            for second, count in pairs(row) do
                if count >= min_frequency and not vocab_set[first .. second] then
                    if best_count == nil or count > best_count or (count == best_count and
                        (first < best_first or (first == best_first and second < best_second))) then
                        best_first, best_second, best_count = first, second, count
                    end
                end
            end
        end
        if best_first == nil then break end
        local merged_symbol = best_first .. best_second
        vocab[#vocab + 1], vocab_set[merged_symbol] = merged_symbol, true
        merges[#merges + 1] = { best_first, best_second }
        for _, record in ipairs(words) do
            local symbols, output, cursor, changed = record.symbols, {}, 1, false
            while cursor <= #symbols do
                if cursor < #symbols and symbols[cursor] == best_first and symbols[cursor + 1] == best_second then
                    output[#output + 1] = merged_symbol
                    changed, cursor = true, cursor + 2
                else
                    output[#output + 1] = symbols[cursor]
                    cursor = cursor + 1
                end
            end
            if changed then record.symbols = output end
        end
    end
    return new_bpe({
        vocab = vocab, merges = merges, byte_level = byte_level, lowercase = lowercase,
        add_prefix_space = add_prefix_space, special_tokens = specials,
        add_bos_token = options.add_bos_token, add_eos_token = options.add_eos_token,
        unk_token = options.unk_token, bos_token = options.bos_token, eos_token = options.eos_token,
    })
end

local function train_wordpiece_array(value, label)
    assert(type(value) == "table", label .. " must be a dense array")
    local length = #value
    for key in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key <= length and key % 1 == 0,
            label .. " must be a dense array")
    end
    return length
end

local function single_codepoint(value, label)
    assert(type(value) == "string" and value ~= "", label .. " must be a single Unicode character")
    local chars = utf8_decode(value)
    assert(#chars == 1 and not chars[1].invalid and chars[1].text == value,
        label .. " must be a single Unicode character")
    return value
end

local function train_wordpiece(texts, options)
    options = check_options(options, {
        vocab_size = true, min_frequency = true, special_tokens = true,
        do_lower_case = true, strip_accents = true, tokenize_chinese_chars = true,
        never_split = true, max_input_chars_per_word = true,
        unk_token = true, sep_token = true, pad_token = true, cls_token = true,
        mask_token = true, bos_token = true, eos_token = true,
        initial_alphabet = true, limit_alphabet = true,
    }, "train_wordpiece")
    local vocab_size = options.vocab_size
    assert(type(vocab_size) == "number" and vocab_size >= 1 and vocab_size < 2^53 and vocab_size % 1 == 0,
        "WordPiece training vocab_size must be a positive exact integer")
    local min_frequency = options.min_frequency == nil and 2 or options.min_frequency
    assert(type(min_frequency) == "number" and min_frequency >= 0 and min_frequency < 2^53
        and min_frequency % 1 == 0,
        "WordPiece training min_frequency must be a nonnegative exact integer")
    local do_lower_case = default(options.do_lower_case, true)
    assert(type(do_lower_case) == "boolean", "WordPiece training do_lower_case must be a boolean")
    local strip_accents_value = default(options.strip_accents, do_lower_case)
    assert(type(strip_accents_value) == "boolean", "WordPiece training strip_accents must be a boolean")
    local tokenize_chinese = default(options.tokenize_chinese_chars, true)
    assert(type(tokenize_chinese) == "boolean", "WordPiece training tokenize_chinese_chars must be a boolean")
    local max_chars = options.max_input_chars_per_word == nil and 100 or options.max_input_chars_per_word
    assert(type(max_chars) == "number" and max_chars >= 1 and max_chars < 2^53 and max_chars % 1 == 0,
        "WordPiece training max_input_chars_per_word must be a positive exact integer")

    local never_split = options.never_split == nil and {} or options.never_split
    local never_length = train_wordpiece_array(never_split, "WordPiece training never_split")
    local never_set, never_tokens = {}, {}
    local never_copy = {}
    for index = 1, never_length do
        local token = never_split[index]
        assert(type(token) == "string" and token ~= "", "WordPiece training never_split entries must be non-empty strings")
        never_copy[index] = token
        if not never_set[token] then
            never_set[token] = true
            never_tokens[#never_tokens + 1] = token
        end
    end

    local unk_token = optional(options.unk_token, "[UNK]")
    local sep_token = optional(options.sep_token, "[SEP]")
    local pad_token = optional(options.pad_token, "[PAD]")
    local cls_token = optional(options.cls_token, "[CLS]")
    local mask_token = optional(options.mask_token, "[MASK]")
    local bos_token = optional(options.bos_token, nil)
    local eos_token = optional(options.eos_token, nil)
    for _, pair in ipairs({ { unk_token, "unk_token" }, { sep_token, "sep_token" }, { pad_token, "pad_token" },
        { cls_token, "cls_token" }, { mask_token, "mask_token" }, { bos_token, "bos_token" },
        { eos_token, "eos_token" } }) do
        local value, label = pair[1], pair[2]
        assert(value == nil or (type(value) == "string" and value ~= ""),
            "WordPiece training " .. label .. " must be a non-empty string or false")
    end

    local special_order, special_set = {}, {}
    local function reserve_special(token)
        if not special_set[token] then
            special_set[token] = true
            special_order[#special_order + 1] = token
        end
    end
    if options.special_tokens ~= nil then
        local length = train_wordpiece_array(options.special_tokens, "WordPiece training special_tokens")
        for index = 1, length do
            local token = options.special_tokens[index]
            assert(type(token) == "string" and token ~= "",
                "WordPiece training special tokens must be non-empty strings")
            reserve_special(token)
        end
    end
    for _, token in ipairs({ unk_token, sep_token, pad_token, cls_token, mask_token, bos_token, eos_token }) do
        if token ~= nil then reserve_special(token) end
    end

    local initial_list, initial_set = {}, {}
    if options.initial_alphabet ~= nil then
        local length = train_wordpiece_array(options.initial_alphabet, "WordPiece training initial_alphabet")
        for index = 1, length do
            local token = single_codepoint(options.initial_alphabet[index],
                "WordPiece training initial_alphabet entry")
            if not initial_set[token] then
                initial_set[token] = true
                initial_list[#initial_list + 1] = token
            end
        end
    end
    local limit_alphabet = options.limit_alphabet
    if limit_alphabet ~= nil then
        assert(type(limit_alphabet) == "number" and limit_alphabet >= 1 and limit_alphabet < 2^53
            and limit_alphabet % 1 == 0,
            "WordPiece training limit_alphabet must be a positive exact integer")
        assert(limit_alphabet >= #initial_list,
            "WordPiece training limit_alphabet must be at least the initial alphabet size")
    end

    local literal_entries = {}
    local literal_seen = {}
    for _, token in ipairs(special_order) do
        if not literal_seen[token] then
            literal_seen[token] = true
            literal_entries[#literal_entries + 1] = {
                content = token, special = true, normalized = false, lstrip = false, rstrip = false,
                single_word = false, match_raw = token,
            }
        end
    end
    for _, token in ipairs(never_tokens) do
        if not literal_seen[token] then
            literal_seen[token] = true
            literal_entries[#literal_entries + 1] = {
                content = token, special = false, normalized = false, lstrip = false, rstrip = false,
                single_word = false, match_raw = token,
            }
        end
    end
    table.sort(literal_entries, function(left, right)
        if #left.content ~= #right.content then return #left.content > #right.content end
        return left.content < right.content
    end)

    local corpus = collect_texts(texts, "WordPiece training")
    local word_counts = {}
    for _, text in ipairs(corpus) do
        for _, segment in ipairs(split_added_tokens(text, literal_entries, nil)) do
            if not segment.literal and segment.text ~= "" then
                for _, item in ipairs(basic_wordpiece_words(segment.text, do_lower_case, strip_accents_value,
                    tokenize_chinese, never_set)) do
                    if item.word then
                        local chars = utf8_decode(item.word)
                        if #chars >= 1 and #chars <= max_chars then
                            word_counts[item.word] = (word_counts[item.word] or 0) + 1
                        end
                    end
                end
            end
        end
    end
    local records = {}
    for word, count in pairs(word_counts) do
        records[#records + 1] = { word = word, count = count, chars = utf8_decode(word) }
    end
    table.sort(records, function(left, right) return left.word < right.word end)

    local char_counts, char_list = {}, {}
    for _, record in ipairs(records) do
        for _, char in ipairs(record.chars) do
            local token = char.text
            if char_counts[token] == nil then
                char_counts[token] = 0
                char_list[#char_list + 1] = token
            end
            char_counts[token] = char_counts[token] + record.count
        end
    end
    for _, token in ipairs(initial_list) do
        if char_counts[token] == nil then
            char_counts[token] = 0
            char_list[#char_list + 1] = token
        end
    end
    if limit_alphabet ~= nil and #char_list > limit_alphabet then
        table.sort(char_list, function(left, right)
            local left_initial, right_initial = initial_set[left] == true, initial_set[right] == true
            if left_initial ~= right_initial then return left_initial end
            if char_counts[left] ~= char_counts[right] then
                return char_counts[left] > char_counts[right]
            end
            return left < right
        end)
        while #char_list > limit_alphabet do table.remove(char_list) end
    end
    table.sort(char_list, function(left, right) return left < right end)
    local base_set = {}
    for _, token in ipairs(char_list) do base_set[token] = true end

    local continuation_set, continuation_list = {}, {}
    for _, record in ipairs(records) do
        for index = 2, #record.chars do
            local token = record.chars[index].text
            if base_set[token] then
                local symbol = "##" .. token
                if not continuation_set[symbol] then
                    continuation_set[symbol] = true
                    continuation_list[#continuation_list + 1] = symbol
                end
            end
        end
    end
    table.sort(continuation_list)

    local vocab, token_to_id = {}, {}
    local function add_token(token)
        if token_to_id[token] == nil then
            vocab[#vocab + 1] = token
            token_to_id[token] = #vocab
        end
    end
    for _, token in ipairs(special_order) do add_token(token) end
    for _, token in ipairs(never_tokens) do add_token(token) end
    for _, token in ipairs(char_list) do add_token(token) end
    for _, token in ipairs(continuation_list) do add_token(token) end
    assert(#vocab <= vocab_size,
        ("WordPiece training vocab_size %d is smaller than the initial vocabulary %d"):format(vocab_size, #vocab))

    for _, record in ipairs(records) do
        local symbols, index = {}, 1
        for char_position, char in ipairs(record.chars) do
            local token = char.text
            if base_set[token] then
                local symbol = char_position > 1 and ("##" .. token) or token
                assert(token_to_id[symbol] ~= nil, "missing WordPiece training symbol: " .. symbol)
                symbols[index] = symbol
                index = index + 1
            end
        end
        record.symbols = symbols
    end

    local threshold = min_frequency < 1 and 1 or min_frequency
    while #vocab < vocab_size do
        local pair_counts = {}
        for _, record in ipairs(records) do
            local symbols = record.symbols
            if #symbols > 1 then
                for index = 1, #symbols - 1 do
                    local first, second = symbols[index], symbols[index + 1]
                    local row = pair_counts[first]
                    if not row then
                        row = {}
                        pair_counts[first] = row
                    end
                    row[second] = (row[second] or 0) + record.count
                end
            end
        end
        local best_first, best_second, best_count, best_first_id, best_second_id
        for first, row in pairs(pair_counts) do
            local first_id = token_to_id[first]
            for second, count in pairs(row) do
                local second_id = token_to_id[second]
                if count >= threshold and (best_count == nil or count > best_count
                    or (count == best_count and (first_id < best_first_id
                        or (first_id == best_first_id and second_id < best_second_id)))) then
                    best_first, best_second, best_count = first, second, count
                    best_first_id, best_second_id = first_id, second_id
                end
            end
        end
        if best_first == nil then break end
        local second_part = best_second
        if second_part:sub(1, 2) == "##" then second_part = second_part:sub(3) end
        local merged_token = best_first .. second_part
        add_token(merged_token)
        for _, record in ipairs(records) do
            local symbols = record.symbols
            if #symbols > 1 then
                local output, cursor, changed = {}, 1, false
                while cursor <= #symbols do
                    if cursor < #symbols and symbols[cursor] == best_first
                        and symbols[cursor + 1] == best_second then
                        output[#output + 1] = merged_token
                        cursor = cursor + 2
                        changed = true
                    else
                        output[#output + 1] = symbols[cursor]
                        cursor = cursor + 1
                    end
                end
                if changed then record.symbols = output end
            end
        end
    end

    return new_wordpiece({
        vocab = vocab,
        do_lower_case = do_lower_case,
        strip_accents = strip_accents_value,
        tokenize_chinese_chars = tokenize_chinese,
        never_split = never_copy,
        max_input_chars_per_word = max_chars,
        unk_token = unk_token or false,
        sep_token = sep_token or false,
        pad_token = pad_token or false,
        cls_token = cls_token or false,
        mask_token = mask_token or false,
        bos_token = bos_token or false,
        eos_token = eos_token or false,
        special_tokens = special_order,
    })
end

return {
    single_codepoint = single_codepoint,
    train_bpe = train_bpe,
    train_wordpiece = train_wordpiece,
    train_wordpiece_array = train_wordpiece_array,
}
