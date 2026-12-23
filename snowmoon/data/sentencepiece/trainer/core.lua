-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Shared SentencePiece v0.2.3 training preprocessing and validation.
-- Implements the identity-normalizer subset of the C++ TrainerInterface used
-- by BPE/WORD/CHAR trainers: option validation, meta pieces, corpus
-- normalization, required chars/coverage, UTF-8/script piece validation,
-- whitespace splitting, and model-state finalization.

local charsmap = require("snowmoon.data.sentencepiece.charsmap")
local dtype = require("snowmoon.core.dtype")
local files = require("snowmoon.data.tokenizer.files")
local normalizer_data = require("snowmoon.data.sentencepiece.normalizer_data")
local format = require("snowmoon.data.sentencepiece.format")
local unicode_script = require("snowmoon.data.sentencepiece.unicode_script")

local core = {}

local K_SPACE_SYMBOL = format.K_SPACE_SYMBOL
local K_SPACE_CP = 0x2581
local K_UNK_SYMBOL = "\226\150\133"
local K_UNK_CP = 0x2585
local K_BOUNDARY_SYMBOL = "\31"
local K_BOUNDARY_CP = 0x001F
local K_REPLACEMENT = format.K_REPLACEMENT
local K_REPLACEMENT_CP = 0xFFFD

local function is_integer(value)
    return type(value) == "number" and value == value and value % 1 == 0
        and math.abs(value) < math.huge
end

local function check_bool(options, name, fallback)
    local value = options[name]
    if value == nil then return fallback end
    assert(type(value) == "boolean", "SentencePiece training " .. name .. " must be a boolean")
    return value
end

local function check_integer(options, name, fallback, minimum, maximum)
    local value = options[name]
    if value == nil then value = fallback end
    assert(is_integer(value) and value >= minimum and value <= maximum,
        "SentencePiece training " .. name .. " must be an exact integer in ["
        .. minimum .. ", " .. maximum .. "]")
    return value
end

local function check_string(options, name, fallback)
    local value = options[name]
    if value == nil then value = fallback end
    assert(type(value) == "string", "SentencePiece training " .. name .. " must be a string")
    return value
end

local function char_codepoint(char)
    local first = char:byte(1)
    if first < 0x80 then return first end
    local length, codepoint
    if first >= 0xC2 and first <= 0xDF then
        length, codepoint = 2, first - 0xC0
    elseif first >= 0xE0 and first <= 0xEF then
        length, codepoint = 3, first - 0xE0
    else
        length, codepoint = 4, first - 0xF0
    end
    for index = 2, length do codepoint = codepoint * 64 + char:byte(index) - 0x80 end
    return codepoint
end

local function decode_codepoints(text, label, allow_invalid)
    local chars, pos = {}, 1
    while pos <= #text do
        local char, length, valid = format.decode_utf8_at(text, pos)
        if not valid then
            if not allow_invalid then error((label or "SentencePiece training text") .. " must be valid UTF-8", 3) end
            char, length = K_REPLACEMENT, 1
        end
        chars[#chars + 1] = {
            char = char, codepoint = char == K_REPLACEMENT and K_REPLACEMENT_CP or char_codepoint(char),
            start = pos, length = length,
        }
        pos = pos + length
    end
    return chars
end

local function validate_utf8(value, label)
    local chars = decode_codepoints(value, label, false)
    for _, entry in ipairs(chars) do
        assert(entry.codepoint ~= 0, label .. " must not contain a null character")
    end
    return chars
end

local function string_array(options, name)
    local values = options[name]
    if values == nil then return {} end
    assert(type(values) == "table", "SentencePiece training " .. name .. " must be an array")
    local length, count = #values, 0
    for key in pairs(values) do
        assert(type(key) == "number" and key >= 1 and key <= length and key % 1 == 0,
            "SentencePiece training " .. name .. " must be a dense array")
        count = count + 1
    end
    assert(count == length, "SentencePiece training " .. name .. " must be a dense array")
    local copy = {}
    for index = 1, length do
        local value = values[index]
        assert(type(value) == "string" and value ~= "",
            "SentencePiece training " .. name .. " entries must be non-empty strings")
        validate_utf8(value, "SentencePiece training " .. name .. " entry")
        copy[index] = value
    end
    return copy
end

local allowed_options = {
    model_type = true, vocab_size = true, character_coverage = true,
    hard_vocab_limit = true, use_all_vocab = true,
    seed_sentencepiece_size = true, shrinking_factor = true, num_sub_iterations = true,
    num_threads = true, max_sentencepiece_length = true, max_sentence_length = true,
    split_by_whitespace = true, split_by_unicode_script = true,
    split_by_number = true, split_digits = true,
    treat_whitespace_as_suffix = true, allow_whitespace_only_pieces = true,
    normalization_rule_name = true, normalization_rule_tsv = true, add_dummy_prefix = true,
    remove_extra_whitespaces = true, escape_whitespaces = true,
    unk_id = true, bos_id = true, eos_id = true, pad_id = true,
    unk_piece = true, bos_piece = true, eos_piece = true, pad_piece = true,
    unk_surface = true, control_symbols = true, user_defined_symbols = true,
    required_chars = true, byte_fallback = true, auto_character_coverage = true,
    add_bos_token = true, add_eos_token = true,
    model_prefix = true, vocabulary_output_piece_score = true,
    input_format = true, seed_sentencepieces_file = true, pretokenization_delimiter = true,
}

function core.validate_options(options)
    assert(options == nil or type(options) == "table", "SentencePiece training options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(allowed_options[key], "unknown SentencePiece training option: " .. tostring(key))
    end
    local model_type = options.model_type
    if model_type == nil then model_type = "unigram" end
    assert(type(model_type) == "string"
        and (model_type == "unigram" or model_type == "bpe" or model_type == "word" or model_type == "char"),
        "SentencePiece training model_type must be 'unigram', 'bpe', 'word', or 'char'")
    local vocab_size = options.vocab_size
    assert(is_integer(vocab_size) and vocab_size >= 1 and vocab_size <= 2147483647,
        "SentencePiece training vocab_size must be an exact integer in [1, 2147483647]")
    local coverage = options.character_coverage == nil and 0.9995 or options.character_coverage
    assert(type(coverage) == "number" and coverage == coverage and coverage >= 0.98 and coverage <= 1,
        "SentencePiece training character_coverage must be in [0.98, 1]")
    coverage = dtype.scalar(coverage)
    local shrinking_factor = options.shrinking_factor == nil and 0.75 or options.shrinking_factor
    assert(type(shrinking_factor) == "number" and shrinking_factor == shrinking_factor
        and shrinking_factor >= 0.5 and shrinking_factor <= 0.95,
        "SentencePiece training shrinking_factor must be in [0.5, 0.95]")
    shrinking_factor = dtype.scalar(shrinking_factor)
    local normalization = check_string(options, "normalization_rule_name", "identity")
    local normalization_tsv = check_string(options, "normalization_rule_tsv", "")
    assert(normalization_tsv == "" or not normalization_tsv:find("\0", 1, true),
        "SentencePiece training normalization_rule_tsv must not contain a null character")
    if normalization_tsv ~= "" then
        assert(normalization == "identity" or normalization == "user_defined",
            "SentencePiece training only supports normalization_rule_name='identity' or 'user_defined' with normalization_rule_tsv")
        normalization = "user_defined"
    else
        assert(normalization == "identity" or normalization == "nmt_nfkc" or normalization == "nmt_nfkc_cf",
            "SentencePiece training only supports normalization_rule_name='identity', 'nmt_nfkc', 'nmt_nfkc_cf' (or custom normalization_rule_tsv)")
    end
    local precompiled_charsmap = ""
    if normalization_tsv ~= "" then
        precompiled_charsmap = charsmap.compile_tsv(normalization_tsv)
    elseif normalization ~= "identity" then
        precompiled_charsmap = normalizer_data.load(normalization)
    end
    local cfg = {
        model_type = model_type, vocab_size = vocab_size, character_coverage = coverage,
        hard_vocab_limit = check_bool(options, "hard_vocab_limit", true),
        use_all_vocab = check_bool(options, "use_all_vocab", false),
        seed_sentencepiece_size = check_integer(options, "seed_sentencepiece_size",
            1000000, 0, 2147483647),
        shrinking_factor = shrinking_factor,
        num_sub_iterations = check_integer(options, "num_sub_iterations", 2, 1, 10),
        num_threads = check_integer(options, "num_threads", 16, 1, 1024),
        max_sentencepiece_length = check_integer(options, "max_sentencepiece_length", 16, 1, 512),
        max_sentence_length = check_integer(options, "max_sentence_length", 4192, 10, 1073741824),
        split_by_whitespace = check_bool(options, "split_by_whitespace", true),
        split_by_unicode_script = check_bool(options, "split_by_unicode_script", true),
        split_by_number = check_bool(options, "split_by_number", true),
        split_digits = check_bool(options, "split_digits", false),
        treat_whitespace_as_suffix = check_bool(options, "treat_whitespace_as_suffix", false),
        allow_whitespace_only_pieces = check_bool(options, "allow_whitespace_only_pieces", false),
        normalization_rule_name = normalization,
        normalization_rule_tsv = normalization_tsv,
        precompiled_charsmap = precompiled_charsmap,
        add_dummy_prefix = check_bool(options, "add_dummy_prefix", true),
        remove_extra_whitespaces = check_bool(options, "remove_extra_whitespaces", true),
        escape_whitespaces = check_bool(options, "escape_whitespaces", true),
        byte_fallback = check_bool(options, "byte_fallback", false),
        auto_character_coverage = check_bool(options, "auto_character_coverage", false),
        add_bos_token = check_bool(options, "add_bos_token", false),
        add_eos_token = check_bool(options, "add_eos_token", false),
        unk_id = check_integer(options, "unk_id", 0, -1, 2147483647),
        bos_id = check_integer(options, "bos_id", 1, -1, 2147483647),
        eos_id = check_integer(options, "eos_id", 2, -1, 2147483647),
        pad_id = check_integer(options, "pad_id", -1, -1, 2147483647),
        unk_piece = check_string(options, "unk_piece", "<unk>"),
        bos_piece = check_string(options, "bos_piece", "<s>"),
        eos_piece = check_string(options, "eos_piece", "</s>"),
        pad_piece = check_string(options, "pad_piece", "<pad>"),
        unk_surface = check_string(options, "unk_surface", " \226\129\135 "),
        control_symbols = string_array(options, "control_symbols"),
        user_defined_symbols = string_array(options, "user_defined_symbols"),
        required_chars = check_string(options, "required_chars", ""),
        model_prefix = options.model_prefix,
        vocabulary_output_piece_score = check_bool(options, "vocabulary_output_piece_score", true),
        input_format = check_string(options, "input_format", "text"),
        seed_sentencepieces_file = check_string(options, "seed_sentencepieces_file", ""),
        pretokenization_delimiter = check_string(options, "pretokenization_delimiter", ""),
    }
    assert(cfg.input_format == "text" or cfg.input_format == "tsv",
        "SentencePiece training input_format must be 'text' or 'tsv'")
    assert(cfg.seed_sentencepieces_file == "" or (cfg.model_type == "unigram"
        and not cfg.seed_sentencepieces_file:find("\0", 1, true)),
        "SentencePiece training seed_sentencepieces_file is only supported for UNIGRAM model")
    assert(cfg.pretokenization_delimiter == "" or cfg.model_type == "unigram"
        or cfg.model_type == "bpe",
        "SentencePiece training pretokenization_delimiter is only supported for UNIGRAM or BPE models")
    validate_utf8(cfg.pretokenization_delimiter, "SentencePiece training pretokenization_delimiter")
    if cfg.model_prefix ~= nil then
        assert(type(cfg.model_prefix) == "string" and cfg.model_prefix ~= ""
            and not cfg.model_prefix:find("\0", 1, true),
            "SentencePiece training model_prefix must be a non-empty string")
    end
    assert(cfg.escape_whitespaces, "SentencePiece training requires escape_whitespaces=true")
    if cfg.auto_character_coverage then
        assert(cfg.model_type == "bpe" or cfg.model_type == "unigram",
            "SentencePiece training auto_character_coverage is only supported for BPE or Unigram")
        assert(cfg.byte_fallback,
            "SentencePiece training auto_character_coverage requires byte_fallback=true")
        assert(cfg.required_chars == "",
            "SentencePiece training auto_character_coverage cannot be used together with required_chars")
    end
    assert(not (cfg.use_all_vocab and (cfg.model_type == "bpe" or cfg.model_type == "unigram")),
        "SentencePiece training use_all_vocab is only valid for word or char models")
    assert(cfg.byte_fallback or cfg.unk_id >= 0,
        "SentencePiece training " .. cfg.unk_piece .. " must be defined unless byte_fallback is true")
    for _, name in ipairs({ "unk_piece", "bos_piece", "eos_piece", "pad_piece" }) do
        assert(cfg[name] ~= "", "SentencePiece training " .. name .. " must be non-empty")
        validate_utf8(cfg[name], "SentencePiece training " .. name)
    end
    validate_utf8(cfg.unk_surface, "SentencePiece training unk_surface")
    validate_utf8(cfg.required_chars, "SentencePiece training required_chars")
    return cfg
end

local function init_meta_pieces(cfg)
    local meta = {}
    local has_unk = false
    local function insert_id(id, piece)
        if id < 0 then return end
        assert(id < cfg.vocab_size,
            "SentencePiece training meta piece id must be smaller than vocab_size: " .. id)
        assert(meta[id] == nil, "SentencePiece training meta piece id is duplicated: " .. id)
        if piece == cfg.unk_piece then
            assert(not has_unk, cfg.unk_piece .. " is already defined")
            has_unk = true
        end
        meta[id] = { piece = piece, type = piece == cfg.unk_piece and "unknown" or "control" }
    end
    insert_id(cfg.unk_id, cfg.unk_piece)
    insert_id(cfg.bos_id, cfg.bos_piece)
    insert_id(cfg.eos_id, cfg.eos_piece)
    insert_id(cfg.pad_id, cfg.pad_piece)
    if not cfg.byte_fallback then
        assert(has_unk, cfg.unk_piece .. " must be defined.")
    end
    local duplicate = {}
    local function insert_symbol(piece, kind)
        assert(piece ~= cfg.unk_piece,
            cfg.unk_piece .. " must not be defined with control_symbols and user_defined_symbols")
        assert(not duplicate[piece], piece .. " is already defined. duplicated symbols are not allowed.")
        duplicate[piece] = true
        if piece == cfg.bos_piece and cfg.bos_id >= 0 then
            meta[cfg.bos_id].type = kind
        elseif piece == cfg.eos_piece and cfg.eos_id >= 0 then
            meta[cfg.eos_id].type = kind
        elseif piece == cfg.pad_piece and cfg.pad_id >= 0 then
            meta[cfg.pad_id].type = kind
        else
            local id = 0
            while meta[id] ~= nil do id = id + 1 end
            meta[id] = { piece = piece, type = kind }
        end
    end
    for _, piece in ipairs(cfg.control_symbols) do insert_symbol(piece, "control") end
    for _, piece in ipairs(cfg.user_defined_symbols) do
        insert_symbol(piece, "user_defined")
        if cfg.model_type == "word" and piece:sub(1, #K_SPACE_SYMBOL) ~= K_SPACE_SYMBOL then
            insert_symbol(K_SPACE_SYMBOL .. piece, "user_defined")
        end
    end
    if cfg.byte_fallback then
        for byte = 0, 255 do
            insert_symbol(string.format("<0x%02X>", byte), "byte")
        end
    end
    local count = 0
    local strings, seen = {}, {}
    for _, entry in pairs(meta) do
        count = count + 1
        if not seen[entry.piece] then
            seen[entry.piece] = true
            strings[#strings + 1] = entry.piece
        end
    end
    assert(count <= cfg.vocab_size,
        ("SentencePiece training meta pieces (%d) exceed vocab_size %d"):format(count, cfg.vocab_size))
    table.sort(strings, function(left, right)
        if #left ~= #right then return #left > #right end
        return left < right
    end)
    return meta, count, strings
end

local function replace_meta_pieces(text, meta_strings)
    if #meta_strings == 0 then return text end
    local out, pos = {}, 1
    while pos <= #text do
        local matched
        for _, piece in ipairs(meta_strings) do
            if text:sub(pos, pos + #piece - 1) == piece then
                matched = piece
                break
            end
        end
        if matched then
            out[#out + 1] = K_BOUNDARY_SYMBOL
            pos = pos + #matched
        else
            local char, length = format.decode_utf8_at(text, pos)
            out[#out + 1] = char
            pos = pos + (length > 0 and length or 1)
        end
    end
    return table.concat(out)
end

local function split_into_words(text, treat_ws_as_suffix, allow_ws_only)
    local chars = decode_codepoints(text, "SentencePiece training text", false)
    local result = {}
    local in_ws_sequence = false
    if treat_ws_as_suffix then
        if #chars > 0 then result[1] = "" end
        for index = 1, #chars do
            local char = chars[index].char
            local is_ws = char == K_SPACE_SYMBOL
            if is_ws then
                in_ws_sequence = true
            elseif in_ws_sequence then
                if allow_ws_only then result[#result + 1] = "" end
                in_ws_sequence = false
            end
            result[#result] = result[#result] .. char
            if index < #chars and is_ws and not allow_ws_only then result[#result + 1] = "" end
        end
    else
        for index = 1, #chars do
            local char = chars[index].char
            local is_ws = char == K_SPACE_SYMBOL
            if index == 1 or (is_ws and (not in_ws_sequence or not allow_ws_only)) then
                result[#result + 1] = ""
                in_ws_sequence = true
            end
            if in_ws_sequence and not is_ws then in_ws_sequence = false end
            result[#result] = result[#result] .. char
        end
    end
    return result
end

local function is_unicode_decimal_number(codepoint)
    return (codepoint >= 0x30 and codepoint <= 0x39)
        or (codepoint >= 0xFF10 and codepoint <= 0xFF19)
end

local ANY_SCRIPT = "ANY"

function core.is_valid_piece(cfg, piece)
    local chars = decode_codepoints(piece, "SentencePiece piece", false)
    if #chars == 0 or #chars > cfg.max_sentencepiece_length then return false end
    local all_whitespace = true
    for _, entry in ipairs(chars) do
        if entry.codepoint ~= K_SPACE_CP then all_whitespace = false; break end
    end
    local previous_script = ANY_SCRIPT
    for index, entry in ipairs(chars) do
        local codepoint = entry.codepoint
        local pos = index - 1
        if codepoint == K_UNK_CP or codepoint == 0 or codepoint == K_BOUNDARY_CP
            or codepoint == 0x20 or codepoint > 0x10FFFF
            or (codepoint >= 0xD800 and codepoint <= 0xDFFF) then
            return false
        end
        if codepoint == K_SPACE_CP then
            if not cfg.allow_whitespace_only_pieces or not all_whitespace then
                if cfg.treat_whitespace_as_suffix then
                    if (cfg.split_by_whitespace and pos < #chars - 1)
                        or ((not cfg.split_by_whitespace) and pos < #chars - 1 and pos == 0) then
                        return false
                    end
                else
                    if (cfg.split_by_whitespace and pos > 0)
                        or ((not cfg.split_by_whitespace) and pos > 0 and pos == #chars - 1) then
                        return false
                    end
                end
            end
        else
            local script = unicode_script(codepoint)
            if script == "U_Hiragana" or script == "U_Katakana" or codepoint == 0x30FC then
                script = "U_Han"
            elseif script == "U_Inherited" then
                script = previous_script
            end
            if not cfg.split_by_number and is_unicode_decimal_number(codepoint) then
                script = ANY_SCRIPT
            end
            if cfg.split_digits and is_unicode_decimal_number(codepoint) and #chars > 1 then
                return false
            end
            if cfg.split_by_unicode_script and script ~= ANY_SCRIPT
                and previous_script ~= ANY_SCRIPT and previous_script ~= script then
                return false
            end
            previous_script = script
        end
    end
    return true
end

local function sorted_required(context)
    local entries = {}
    for _, entry in pairs(context.required_chars) do entries[#entries + 1] = entry end
    table.sort(entries, function(left, right)
        if left.count ~= right.count then return left.count > right.count end
        return left.codepoint < right.codepoint
    end)
    return entries
end

function core.split_sentences_by_whitespace(context)
    local cfg = context.cfg
    local tokens = {}
    for _, sentence in ipairs(context.sentences) do
        for _, word in ipairs(split_into_words(sentence.text,
            cfg.treat_whitespace_as_suffix, cfg.allow_whitespace_only_pieces)) do
            tokens[word] = (tokens[word] or 0) + sentence.weight
        end
    end
    local result = {}
    for word, weight in pairs(tokens) do result[#result + 1] = { text = word, weight = weight } end
    table.sort(result, function(left, right)
        if left.weight ~= right.weight then return left.weight > right.weight end
        return left.text < right.text
    end)
    return result
end

local function split_tsv_line(line, line_number)
    local fields = {}
    local pos = 1
    while true do
        local stop = line:find("\t", pos, true)
        if stop == nil then
            fields[#fields + 1] = line:sub(pos)
            break
        end
        fields[#fields + 1] = line:sub(pos, stop - 1)
        pos = stop + 1
    end
    assert(#fields == 2 and fields[2] ~= "",
        ("SentencePiece training input_format='tsv' line %d must be word<TAB>freq"):format(line_number))
    assert(fields[2]:match("^%d+$") ~= nil,
        ("SentencePiece training input_format='tsv' line %d could not parse frequency"):format(line_number))
    local frequency = tonumber(fields[2])
    assert(frequency ~= nil and frequency >= 1 and frequency < 2^53 and frequency % 1 == 0,
        ("SentencePiece training input_format='tsv' line %d frequency must be a positive integer"):format(line_number))
    return fields[1], frequency
end

local function replace_literal(text, needle, replacement)
    if needle == "" then return text end
    local out, pos = {}, 1
    while true do
        local start_at, end_at = text:find(needle, pos, true)
        if start_at == nil then
            out[#out + 1] = text:sub(pos)
            break
        end
        out[#out + 1] = text:sub(pos, start_at - 1)
        out[#out + 1] = replacement
        pos = end_at + 1
    end
    return table.concat(out)
end

local function prepare(texts, cfg)
    local corpus = files.collect_texts(texts, "SentencePiece training")
    local meta, meta_count, meta_strings = init_meta_pieces(cfg)
    local normalizer_spec = {
        name = cfg.normalization_rule_name,
        precompiled_charsmap = cfg.precompiled_charsmap,
        normalization_rule_tsv = cfg.normalization_rule_tsv,
        add_dummy_prefix = cfg.add_dummy_prefix,
        remove_extra_whitespaces = cfg.remove_extra_whitespaces,
        escape_whitespaces = true,
    }
    local normalizer_trainer = { treat_whitespace_as_suffix = cfg.treat_whitespace_as_suffix }
    local normalizer = format.build_normalizer(normalizer_spec, normalizer_trainer, {})
    local sentences = {}
    for line_number, raw_line in ipairs(corpus) do
        assert(type(raw_line) == "string", "SentencePiece training texts must be strings")
        local line, weight = raw_line, 1
        if cfg.input_format == "tsv" then
            line, weight = split_tsv_line(raw_line, line_number)
        end
        if line ~= "" and #line <= cfg.max_sentence_length
            and line:find(K_UNK_SYMBOL, 1, true) == nil then
            validate_utf8(line, "SentencePiece training text")
            local normalized = format.normalize_text(normalizer, line)
            normalized = replace_meta_pieces(normalized, meta_strings)
            if cfg.pretokenization_delimiter ~= "" then
                normalized = replace_literal(normalized, cfg.pretokenization_delimiter, K_BOUNDARY_SYMBOL)
            end
            sentences[#sentences + 1] = { text = normalized, weight = weight }
        end
    end
    assert(#sentences > 0, "SentencePiece training corpus has no usable sentences")
    local index = 1
    while index <= #sentences do
        if sentences[index].text == "" then
            sentences[index] = sentences[#sentences]
            sentences[#sentences] = nil
        else
            index = index + 1
        end
    end
    assert(#sentences > 0, "SentencePiece training corpus has no usable sentences")

    local required_chars = {}
    if not cfg.auto_character_coverage then
        local chars_count = {}
        for _, entry in ipairs(decode_codepoints(cfg.required_chars, "SentencePiece training required_chars", false)) do
            if entry.codepoint ~= 0 then
                local record = chars_count[entry.codepoint]
                if record == nil then
                    record = { codepoint = entry.codepoint, char = entry.char,
                        is_required = true, count = 0 }
                    chars_count[entry.codepoint] = record
                else
                    record.is_required = true
                end
            end
        end
        local all_chars_count = 0
        for _, sentence in ipairs(sentences) do
            for _, entry in ipairs(decode_codepoints(sentence.text, "SentencePiece training text", false)) do
                if entry.codepoint == 0x20 then
                    error("SentencePiece training space must not be included in normalized string", 0)
                end
                if entry.codepoint ~= 0 then
                    local record = chars_count[entry.codepoint]
                    if record == nil then
                        record = { codepoint = entry.codepoint, char = entry.char,
                            is_required = false, count = 0 }
                        chars_count[entry.codepoint] = record
                    end
                    record.count = record.count + sentence.weight
                    all_chars_count = all_chars_count + sentence.weight
                end
            end
        end
        assert(all_chars_count > 0, "SentencePiece training corpus has no characters")
        local ordered_chars = {}
        for _, record in pairs(chars_count) do ordered_chars[#ordered_chars + 1] = record end
        table.sort(ordered_chars, function(left, right)
            if left.is_required ~= right.is_required then return left.is_required end
            if left.count ~= right.count then return left.count > right.count end
            return left.codepoint < right.codepoint
        end)
        required_chars = {}
        local accumulated = 0
        for _, record in ipairs(ordered_chars) do
            local coverage = accumulated / all_chars_count
            if not cfg.use_all_vocab and coverage >= cfg.character_coverage then break end
            accumulated = accumulated + record.count
            if record.codepoint ~= K_BOUNDARY_CP then
                assert(record.codepoint ~= K_UNK_CP,
                    "SentencePiece training required_chars must not include " .. K_UNK_SYMBOL)
                required_chars[record.codepoint] = record
            end
        end
        for _, sentence in ipairs(sentences) do
            local parts = {}
            for _, entry in ipairs(decode_codepoints(sentence.text, "SentencePiece training text", false)) do
                if required_chars[entry.codepoint] ~= nil then
                    parts[#parts + 1] = entry.char
                else
                    parts[#parts + 1] = K_UNK_SYMBOL
                end
            end
            sentence.text = table.concat(parts)
        end
    end
    if cfg.model_type ~= "word" and cfg.model_type ~= "char" then
        if cfg.auto_character_coverage then
            assert(meta_count < cfg.vocab_size,
                ("Vocabulary size must be larger than the number of meta pieces (%d vs %d).")
                    :format(cfg.vocab_size, meta_count))
        else
            local count = 0
            for _ in pairs(required_chars) do count = count + 1 end
            assert(count + meta_count <= cfg.vocab_size,
                ("Vocabulary size is smaller than required_chars. %d vs %d. Increase vocab_size or decrease character_coverage with --character_coverage option.")
                    :format(cfg.vocab_size, count + meta_count))
        end
    end
    local context = {
        cfg = cfg, meta = meta, meta_count = meta_count, sentences = sentences,
        required_chars = required_chars, normalizer_spec = normalizer_spec,
        required_sorted = nil,
    }
    context.required_sorted = sorted_required(context)
    return context
end

core.prepare = prepare

function core.finalize(context, final_pieces)
    local cfg = context.cfg
    local pieces, scores, types = {}, {}, {}
    local final_index = 1
    for id = 0, cfg.vocab_size - 1 do
        local meta = context.meta[id]
        if meta ~= nil then
            assert(#pieces == id,
                "SentencePiece training meta piece ID leaves a gap: " .. tostring(id))
            pieces[#pieces + 1], scores[#scores + 1], types[#types + 1] =
                meta.piece, 0.0, meta.type
        elseif final_index <= #final_pieces then
            local entry = final_pieces[final_index]
            pieces[#pieces + 1], scores[#scores + 1], types[#types + 1] =
                entry.piece, dtype.scalar(entry.score), "normal"
            final_index = final_index + 1
        end
    end
    assert(final_index == #final_pieces + 1,
        "SentencePiece training produced more final pieces than fit vocab_size")
    if not (cfg.hard_vocab_limit == false or cfg.model_type == "char" or cfg.use_all_vocab) then
        assert(#pieces == cfg.vocab_size,
            ("Vocabulary size too high (%d). Please set it to a value <= %d.")
                :format(cfg.vocab_size, #pieces))
    end
    local seen = {}
    for index = 1, #pieces do
        assert(type(pieces[index]) == "string" and pieces[index] ~= "",
            "SentencePiece training piece must be a non-empty string")
        assert(not seen[pieces[index]], pieces[index] .. " is already defined")
        seen[pieces[index]] = true
        assert(type(scores[index]) == "number" and scores[index] == scores[index]
            and math.abs(scores[index]) < math.huge, "SentencePiece training piece score must be finite")
    end
    assert(#pieces > 0, "SentencePiece training model contains no pieces")
    return {
        kind = "SentencePiece", format = 1,
        pieces = pieces, scores = scores, types = types,
        trainer = {
            model_type = cfg.model_type,
            byte_fallback = cfg.byte_fallback,
            treat_whitespace_as_suffix = cfg.treat_whitespace_as_suffix,
            unk_piece = cfg.unk_piece, bos_piece = cfg.bos_piece,
            eos_piece = cfg.eos_piece, pad_piece = cfg.pad_piece,
            unk_surface = cfg.unk_surface,
        },
        normalizer = {
            name = cfg.normalization_rule_name,
            precompiled_charsmap = cfg.precompiled_charsmap,
            normalization_rule_tsv = cfg.normalization_rule_tsv,
            add_dummy_prefix = cfg.add_dummy_prefix,
            remove_extra_whitespaces = cfg.remove_extra_whitespaces,
            escape_whitespaces = true,
        },
        add_bos_token = cfg.add_bos_token, add_eos_token = cfg.add_eos_token,
    }
end

core.decode_codepoints = decode_codepoints
core.split_into_words = split_into_words
core.validate_utf8 = validate_utf8
core.K_SPACE_SYMBOL = K_SPACE_SYMBOL
core.K_SPACE_CP = K_SPACE_CP
core.K_UNK_SYMBOL = K_UNK_SYMBOL
core.K_UNK_CP = K_UNK_CP
core.K_BOUNDARY_SYMBOL = K_BOUNDARY_SYMBOL
core.K_BOUNDARY_CP = K_BOUNDARY_CP

return core
