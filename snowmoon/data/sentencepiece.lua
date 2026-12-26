-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local batch_encoding = require("snowmoon.data.batch_encoding")
local common = require("snowmoon.data.tokenizer.common")
local dtype = require("snowmoon.core.dtype")
local format = require("snowmoon.data.sentencepiece.format")
local models = require("snowmoon.data.sentencepiece.models")
local sampling = require("snowmoon.data.sentencepiece.sampling")
local trainer = require("snowmoon.data.sentencepiece.trainer")
local writer = require("snowmoon.data.sentencepiece.writer")

local K_SPACE_SYMBOL = format.K_SPACE_SYMBOL
local MAX_PIECE_BYTES = format.MAX_PIECE_BYTES
local TYPE_NAMES = format.TYPE_NAMES
local TYPE_IDS = format.TYPE_IDS
local copy_strings = format.copy_strings
local copy_numbers = format.copy_numbers
local read_file = format.read_file
local parse_model_proto = format.parse_model_proto
local decode_utf8_at = format.decode_utf8_at
local decode_bytes_replace = format.decode_bytes_replace
local build_normalizer = format.build_normalizer
local normalize_text = format.normalize_text
local normalize_with_offsets = format.normalize_with_offsets
local make_trie = models.make_trie
local trie_insert = models.trie_insert
local encode_content = models.encode_content
local encode_result = models.encode_result
local run_bpe = models.run_bpe
local encode_with_offsets_model = models.encode_with_offsets
local postprocess_items = models.postprocess_items
local unigram_nbest = models.unigram_nbest

local sentencepiece = {}
local methods = {}

local function build_from_parts(parts)
    local pieces = parts.pieces
    local scores = parts.scores
    local types = parts.types
    local trainer = parts.trainer
    local normalizer_spec = parts.normalizer
    local count = #pieces
    assert(type(pieces) == "table" and type(scores) == "table" and type(types) == "table",
        "SentencePiece state requires pieces, scores, and types arrays")
    assert(#scores == count and #types == count, "SentencePiece pieces, scores, and types lengths differ")
    assert(count > 0, "SentencePiece model contains no pieces")
    assert(type(trainer) == "table" and type(normalizer_spec) == "table",
        "SentencePiece model requires trainer and normalizer specs")
    local model_types = { unigram = true, bpe = true, word = true, char = true }
    local model_type = trainer.model_type
    if model_type == nil then model_type = "unigram" end
    assert(type(model_type) == "string" and model_types[model_type],
        "SentencePiece trainer model_type is invalid: " .. tostring(model_type))
    local type_ids = {}
    local piece_to_id = {}
    local piece_by_id = {}
    local score_by_id = {}
    local type_by_id = {}
    local user_pieces = {}
    local min_score = nil
    local unknown_id = nil
    local byte_ids = {}
    local byte_values = {}
    local null_skipped = {}
    for index = 1, count do
        local piece, score, kind = pieces[index], scores[index], types[index]
        assert(type(piece) == "string" and piece ~= "", "SentencePiece pieces must be non-empty strings")
        assert(#piece < MAX_PIECE_BYTES, "SentencePiece piece is too long")
        assert(type(score) == "number" and score == score and math.abs(score) < math.huge,
            "SentencePiece piece score must be finite")
        assert(type(kind) == "string" and TYPE_IDS[kind] ~= nil,
            "SentencePiece piece type is invalid: " .. tostring(kind))
        local skip_piece = false
        if piece:find("\0", 1, true) ~= nil then
            if piece == "\0" and (kind == "unused" or trainer.byte_fallback == true) then
                skip_piece = true
                null_skipped[index] = true
            else
                assert(false, "SentencePiece piece must not include a null character")
            end
        end
        if not skip_piece then
            assert(piece_to_id[piece] == nil, "SentencePiece piece is already defined: " .. piece)
            piece_to_id[piece] = index
        end
        piece_by_id[index], score_by_id[index], type_by_id[index] = piece, score, kind
        if kind == "normal" then
            if min_score == nil or score < min_score then min_score = score end
        elseif kind == "user_defined" then
            user_pieces[#user_pieces + 1] = piece
        elseif kind == "unknown" then
            assert(unknown_id == nil, "SentencePiece unk is already defined")
            unknown_id = index
        elseif kind == "byte" then
            assert(trainer.byte_fallback == true,
                "SentencePiece byte piece is defined although byte_fallback is false")
            local match = piece:match("^<0x(%x%x)>$")
            assert(match ~= nil, "SentencePiece byte piece is invalid: " .. piece)
            local byte_value = tonumber(match, 16)
            assert(piece == string.format("<0x%02X>", byte_value),
                "SentencePiece byte piece must use uppercase hexadecimal: " .. piece)
            assert(byte_values[index] == nil, "SentencePiece byte piece is duplicated: " .. piece)
            assert(byte_ids[byte_value + 1] == nil, "SentencePiece byte value is duplicated: " .. piece)
            byte_values[index] = byte_value
            byte_ids[byte_value + 1] = index
        end
    end
    if model_type == "unigram" then
        assert(min_score ~= nil, "SentencePiece model has no normal pieces")
    end
    if trainer.byte_fallback == true then
        for byte = 0, 255 do
            assert(byte_ids[byte + 1] ~= nil,
                "SentencePiece byte_fallback requires all 256 byte pieces")
        end
    end
    if unknown_id == nil and trainer.byte_fallback ~= true then
        error("SentencePiece unk is not defined")
    end
    local trie, user_trie = make_trie(), make_trie()
    for index = 1, count do
        if not null_skipped[index] then
            local kind = type_by_id[index]
            if kind == "normal" or kind == "user_defined" then
                trie_insert(trie, piece_by_id[index], index)
            end
            if kind == "user_defined" then
                trie_insert(user_trie, piece_by_id[index], index)
            end
        end
    end
    local normalizer = build_normalizer(normalizer_spec, trainer, user_pieces)
    local denormalizer_spec = parts.denormalizer
    local denormalizer, denormalizer_state = nil, nil
    if denormalizer_spec ~= nil then
        assert(type(denormalizer_spec) == "table" and getmetatable(denormalizer_spec) == nil,
            "invalid SentencePiece denormalizer spec")
        denormalizer_state = {
            name = denormalizer_spec.name or "",
            precompiled_charsmap = denormalizer_spec.precompiled_charsmap or "",
            add_dummy_prefix = denormalizer_spec.add_dummy_prefix == true,
            remove_extra_whitespaces = denormalizer_spec.remove_extra_whitespaces == true,
            escape_whitespaces = denormalizer_spec.escape_whitespaces == true,
            normalization_rule_tsv = denormalizer_spec.normalization_rule_tsv or "",
        }
        if denormalizer_state.precompiled_charsmap ~= "" then
            denormalizer = build_normalizer(denormalizer_state,
                { treat_whitespace_as_suffix = false }, {})
        else
            denormalizer_state = nil
        end
    end
    local add_bos = parts.add_bos_token == true
    local add_eos = parts.add_eos_token == true
    local function control_id(name)
        if type(name) ~= "string" or name == "" then return nil end
        local id = piece_to_id[name]
        if id ~= nil and type_by_id[id] == "control" then return id end
        return nil
    end
    local bos_id = control_id(trainer.bos_piece or "<s>")
    local eos_id = control_id(trainer.eos_piece or "</s>")
    local pad_id = control_id(trainer.pad_piece or "<pad>")
    if add_bos then assert(bos_id ~= nil, "SentencePiece add_bos_token requires a BOS control token") end
    if add_eos then assert(eos_id ~= nil, "SentencePiece add_eos_token requires an EOS control token") end
    return setmetatable({
        _kind = "SentencePiece", _pieces = piece_by_id, _scores = score_by_id, _types = type_by_id,
        _token_to_id = piece_to_id, _min_score = min_score, _unknown_id = unknown_id,
        _byte_fallback = trainer.byte_fallback == true, _byte_ids = byte_ids, _byte_values = byte_values,
        _trie = trie, _user_trie = user_trie, _normalizer = normalizer,
        _denormalizer = denormalizer, _denormalizer_state = denormalizer_state,
        _trainer = {
            model_type = model_type, byte_fallback = trainer.byte_fallback == true,
            treat_whitespace_as_suffix = trainer.treat_whitespace_as_suffix == true,
            unk_piece = trainer.unk_piece or "<unk>", bos_piece = trainer.bos_piece or "<s>",
            eos_piece = trainer.eos_piece or "</s>", pad_piece = trainer.pad_piece or "<pad>",
            unk_surface = trainer.unk_surface or " \226\129\135 ",
        },
        _bos_id = bos_id, _eos_id = eos_id, _pad_id = pad_id,
        _add_bos_token = add_bos, _add_eos_token = add_eos,
    }, { __index = methods })
end

local function validate_id(self, id)
    assert(type(id) == "number" and id >= 1 and id <= #self._pieces and id % 1 == 0,
        "token id is out of range")
    return id
end

function methods:tokenize(text, options)
    assert(type(text) == "string", "SentencePiece tokenize expects a string")
    assert(options == nil or type(options) == "table", "SentencePiece tokenize options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "unk_piece" or key == "reverse",
            "unknown SentencePiece tokenize option: " .. tostring(key))
    end
    assert(options.unk_piece == nil or type(options.unk_piece) == "boolean",
        "SentencePiece tokenize unk_piece must be a boolean")
    assert(options.reverse == nil or type(options.reverse) == "boolean",
        "SentencePiece tokenize reverse must be a boolean")
    local _, tokens = encode_content(self, text, options.unk_piece == true)
    if options.reverse then
        local reversed = {}
        for index = 1, #tokens do reversed[index] = tokens[#tokens - index + 1] end
        return reversed
    end
    return tokens
end

function methods:normalize(text)
    assert(type(text) == "string", "SentencePiece normalize expects a string")
    return normalize_text(self._normalizer, text)
end

function methods:encode(text, options)
    assert(type(text) == "string", "SentencePiece encode expects a string")
    local allowed = { add_special_tokens = true, max_length = true, truncation = true,
        add_bos = true, add_eos = true, unk_piece = true, reverse = true }
    assert(options == nil or type(options) == "table", "SentencePiece encode options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(allowed[key], "unknown SentencePiece encode option: " .. tostring(key))
    end
    assert(options.add_special_tokens == nil or type(options.add_special_tokens) == "boolean",
        "SentencePiece encode add_special_tokens must be a boolean")
    assert(options.add_bos == nil or type(options.add_bos) == "boolean",
        "SentencePiece encode add_bos must be a boolean")
    assert(options.add_eos == nil or type(options.add_eos) == "boolean",
        "SentencePiece encode add_eos must be a boolean")
    assert(options.unk_piece == nil or type(options.unk_piece) == "boolean",
        "SentencePiece encode unk_piece must be a boolean")
    assert(options.reverse == nil or type(options.reverse) == "boolean",
        "SentencePiece encode reverse must be a boolean")
    local add_special = options.add_special_tokens ~= false
    local add_bos = options.add_bos
    if add_bos == nil then add_bos = add_special and self._add_bos_token end
    local add_eos = options.add_eos
    if add_eos == nil then add_eos = add_special and self._add_eos_token end
    if add_bos then assert(self._bos_id ~= nil, "SentencePiece bos_token is not in vocabulary") end
    if add_eos then assert(self._eos_id ~= nil, "SentencePiece eos_token is not in vocabulary") end
    local ids = encode_content(self, text, options.unk_piece == true)
    if options.reverse then
        local reversed = {}
        for index = 1, #ids do reversed[index] = ids[#ids - index + 1] end
        ids = reversed
    end
    if options.max_length ~= nil then
        assert(type(options.max_length) == "number" and options.max_length >= 1 and options.max_length < 2^53
            and options.max_length % 1 == 0, "SentencePiece encode max_length must be a positive exact integer")
        assert(options.truncation == nil or type(options.truncation) == "boolean",
            "SentencePiece encode truncation must be a boolean")
        if options.truncation ~= false then
            local limit = options.max_length - (add_bos and 1 or 0) - (add_eos and 1 or 0)
            assert(limit >= 0, "SentencePiece encode max_length is smaller than the added special tokens")
            if #ids > limit then
                local truncated = {}
                for index = 1, limit do truncated[index] = ids[index] end
                ids = truncated
            end
        end
    end
    local output = {}
    if add_bos then output[#output + 1] = self._bos_id end
    for index = 1, #ids do output[#output + 1] = ids[index] end
    if add_eos then output[#output + 1] = self._eos_id end
    return output
end

function methods:sample_encode(text, options)
    assert(type(text) == "string", "SentencePiece sample_encode expects a string")
    assert(options == nil or type(options) == "table", "SentencePiece sample_encode options must be a table")
    options = options or {}
    local allowed = { nbest_size = true, alpha = true, source = true,
        add_special_tokens = true, max_length = true, truncation = true,
        add_bos = true, add_eos = true, unk_piece = true, reverse = true }
    for key in pairs(options) do
        assert(allowed[key], "unknown SentencePiece sample_encode option: " .. tostring(key))
    end
    local nbest_size = options.nbest_size
    if nbest_size == nil then nbest_size = -1 end
    assert(type(nbest_size) == "number" and nbest_size == nbest_size
        and nbest_size % 1 == 0 and nbest_size <= 512 and nbest_size >= -2147483648,
        "SentencePiece sample_encode nbest_size must be an exact integer <= 512")
    local raw_alpha = options.alpha
    if raw_alpha == nil then raw_alpha = 0.1 end
    assert(type(raw_alpha) == "number" and raw_alpha == raw_alpha
        and raw_alpha >= 0 and raw_alpha < math.huge
        and dtype.scalar(raw_alpha) < math.huge,
        "SentencePiece sample_encode alpha must be non-negative and finite in float32")
    local alpha = dtype.scalar(raw_alpha)
    for _, name in ipairs({ "add_special_tokens", "add_bos", "add_eos", "unk_piece", "reverse" }) do
        assert(options[name] == nil or type(options[name]) == "boolean",
            "SentencePiece sample_encode " .. name .. " must be a boolean")
    end
    assert(options.truncation == nil or type(options.truncation) == "boolean",
        "SentencePiece sample_encode truncation must be a boolean")
    local add_special = options.add_special_tokens ~= false
    local add_bos = options.add_bos
    if add_bos == nil then add_bos = add_special and self._add_bos_token end
    local add_eos = options.add_eos
    if add_eos == nil then add_eos = add_special and self._add_eos_token end
    if add_bos then assert(self._bos_id ~= nil, "SentencePiece bos_token is not in vocabulary") end
    if add_eos then assert(self._eos_id ~= nil, "SentencePiece eos_token is not in vocabulary") end
    local content_limit
    if options.max_length ~= nil then
        assert(type(options.max_length) == "number" and options.max_length >= 1
            and options.max_length < 2^53 and options.max_length % 1 == 0,
            "SentencePiece sample_encode max_length must be a positive exact integer")
        if options.truncation ~= false then
            content_limit = options.max_length - (add_bos and 1 or 0) - (add_eos and 1 or 0)
            assert(content_limit >= 0,
                "SentencePiece sample_encode max_length is smaller than the added special tokens")
        end
    end
    local model_type = self._trainer.model_type
    assert(model_type == "bpe" or model_type == "unigram",
        "SentencePiece SampleEncode is not available for the current model")
    local stochastic
    if model_type == "bpe" then
        stochastic = alpha > 0 and alpha < 1
    else
        stochastic = nbest_size < 0 or nbest_size > 1
    end
    local source = options.source
    if stochastic then
        assert(source ~= nil, "SentencePiece sample_encode requires a random key or generator in source")
    end
    local sampler = sampling.new_sampler(source)
    local normalized = normalize_text(self._normalizer, text)
    local items
    if model_type == "bpe" then
        local dropout
        if alpha >= 1 then
            dropout = { alpha = alpha }
        elseif alpha > 0 then
            dropout = { alpha = alpha, skip = function() return sampler:coin(alpha) end }
        end
        items = run_bpe(self, normalized, dropout)
    elseif nbest_size < 0 then
        items = sampling.unigram_lattice_sample(self, normalized, alpha, sampler)
    elseif nbest_size <= 1 then
        items = encode_result(self, normalized)
    else
        items = sampling.unigram_nbest_sample(self, normalized, nbest_size, alpha, sampler)
    end
    local ids, tokens = postprocess_items(self, items, options.unk_piece == true)
    if options.reverse then
        local reversed_ids, reversed_tokens = {}, {}
        for index = 1, #ids do
            reversed_ids[index] = ids[#ids - index + 1]
            reversed_tokens[index] = tokens[#tokens - index + 1]
        end
        ids, tokens = reversed_ids, reversed_tokens
    end
    if content_limit ~= nil and #ids > content_limit then
        local kept_ids, kept_tokens = {}, {}
        for index = 1, content_limit do
            kept_ids[index], kept_tokens[index] = ids[index], tokens[index]
        end
        ids, tokens = kept_ids, kept_tokens
    end
    local out_ids, out_tokens = {}, {}
    if add_bos then
        out_ids[#out_ids + 1] = self._bos_id
        out_tokens[#out_tokens + 1] = self._pieces[self._bos_id]
    end
    for index = 1, #ids do
        out_ids[#out_ids + 1] = ids[index]
        out_tokens[#out_tokens + 1] = tokens[index]
    end
    if add_eos then
        out_ids[#out_ids + 1] = self._eos_id
        out_tokens[#out_tokens + 1] = self._pieces[self._eos_id]
    end
    return { ids = out_ids, tokens = out_tokens }
end

function methods:nbest(text, options)
    assert(type(text) == "string", "SentencePiece nbest expects a string")
    assert(options == nil or type(options) == "table", "SentencePiece nbest options must be a table")
    options = options or {}
    local allowed = { nbest_size = true, add_special_tokens = true, add_bos = true, add_eos = true,
        unk_piece = true, reverse = true }
    for key in pairs(options) do
        assert(allowed[key], "unknown SentencePiece nbest option: " .. tostring(key))
    end
    local nbest_size = options.nbest_size == nil and 1 or options.nbest_size
    assert(type(nbest_size) == "number" and nbest_size >= 1 and nbest_size <= 512
        and nbest_size < 2^53 and nbest_size % 1 == 0,
        "SentencePiece nbest_size must be an integer in [1, 512]")
    for _, name in ipairs({ "add_special_tokens", "add_bos", "add_eos", "unk_piece", "reverse" }) do
        assert(options[name] == nil or type(options[name]) == "boolean",
            "SentencePiece nbest " .. name .. " must be a boolean")
    end
    local add_special = options.add_special_tokens ~= false
    local add_bos = options.add_bos
    if add_bos == nil then add_bos = add_special and self._add_bos_token end
    local add_eos = options.add_eos
    if add_eos == nil then add_eos = add_special and self._add_eos_token end
    if add_bos then assert(self._bos_id ~= nil, "SentencePiece bos_token is not in vocabulary") end
    if add_eos then assert(self._eos_id ~= nil, "SentencePiece eos_token is not in vocabulary") end
    assert(self._trainer.model_type == "unigram",
        "SentencePiece NBestEncode is not available for the current model")
    local normalized = normalize_text(self._normalizer, text)
    local results = unigram_nbest(self, normalized, nbest_size)
    local output = {}
    for result_index = 1, #results do
        local result = results[result_index]
        local ids, tokens = postprocess_items(self, result.items, options.unk_piece == true)
        if options.reverse then
            local reversed_ids, reversed_tokens = {}, {}
            for index = 1, #ids do
                reversed_ids[index] = ids[#ids - index + 1]
                reversed_tokens[index] = tokens[#tokens - index + 1]
            end
            ids, tokens = reversed_ids, reversed_tokens
        end
        local out_ids, out_tokens = {}, {}
        if add_bos then
            out_ids[1], out_tokens[1] = self._bos_id, self._pieces[self._bos_id]
        end
        for index = 1, #ids do
            out_ids[#out_ids + 1], out_tokens[#out_tokens + 1] = ids[index], tokens[index]
        end
        if add_eos then
            out_ids[#out_ids + 1], out_tokens[#out_tokens + 1] = self._eos_id, self._pieces[self._eos_id]
        end
        output[result_index] = { ids = out_ids, tokens = out_tokens, score = result.score }
    end
    return output
end

function methods:encode_with_offsets(text, options)
    assert(type(text) == "string", "SentencePiece encode_with_offsets expects a string")
    local allowed = { add_special_tokens = true, max_length = true, truncation = true,
        add_bos = true, add_eos = true, unk_piece = true, reverse = true }
    assert(options == nil or type(options) == "table", "SentencePiece encode_with_offsets options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(allowed[key], "unknown SentencePiece encode_with_offsets option: " .. tostring(key))
    end
    for _, name in ipairs({ "add_special_tokens", "add_bos", "add_eos", "unk_piece", "reverse" }) do
        assert(options[name] == nil or type(options[name]) == "boolean",
            "SentencePiece encode_with_offsets " .. name .. " must be a boolean")
    end
    local add_special = options.add_special_tokens ~= false
    local add_bos = options.add_bos
    if add_bos == nil then add_bos = add_special and self._add_bos_token end
    local add_eos = options.add_eos
    if add_eos == nil then add_eos = add_special and self._add_eos_token end
    if add_bos then assert(self._bos_id ~= nil, "SentencePiece bos_token is not in vocabulary") end
    if add_eos then assert(self._eos_id ~= nil, "SentencePiece eos_token is not in vocabulary") end
    local normalized, norm_map = normalize_with_offsets(self._normalizer, text)
    local byte_to_char = { [0] = 0 }
    local pos, char_count = 1, 0
    while pos <= #text do
        local _, length, valid = decode_utf8_at(text, pos)
        if not valid or length == 0 then length = 1 end
        char_count = char_count + 1
        byte_to_char[pos + length - 1] = char_count
        pos = pos + length
    end
    local ids, tokens, offsets = encode_with_offsets_model(self, normalized, norm_map,
        byte_to_char, options.unk_piece == true)
    if options.reverse then
        local ids_reversed, tokens_reversed, offsets_reversed = {}, {}, {}
        for index = 1, #ids do
            ids_reversed[index] = ids[#ids - index + 1]
            tokens_reversed[index] = tokens[#tokens - index + 1]
            offsets_reversed[index] = offsets[#offsets - index + 1]
        end
        ids, tokens, offsets = ids_reversed, tokens_reversed, offsets_reversed
    end
    if options.max_length ~= nil then
        assert(type(options.max_length) == "number" and options.max_length >= 1 and options.max_length < 2^53
            and options.max_length % 1 == 0,
            "SentencePiece encode_with_offsets max_length must be a positive exact integer")
        assert(options.truncation == nil or type(options.truncation) == "boolean",
            "SentencePiece encode_with_offsets truncation must be a boolean")
        if options.truncation ~= false then
            local limit = options.max_length - (add_bos and 1 or 0) - (add_eos and 1 or 0)
            assert(limit >= 0,
                "SentencePiece encode_with_offsets max_length is smaller than the added special tokens")
            if #ids > limit then
                local kept_ids, kept_tokens, kept_offsets = {}, {}, {}
                for index = 1, limit do
                    kept_ids[index], kept_tokens[index], kept_offsets[index] =
                        ids[index], tokens[index], offsets[index]
                end
                ids, tokens, offsets = kept_ids, kept_tokens, kept_offsets
            end
        end
    end
    local out_ids, out_tokens, out_offsets = {}, {}, {}
    if add_bos then
        out_ids[#out_ids + 1] = self._bos_id
        out_tokens[#out_tokens + 1] = self._pieces[self._bos_id]
        out_offsets[#out_offsets + 1] = { begin_offset = 0, end_offset = 0 }
    end
    for index = 1, #ids do
        out_ids[#out_ids + 1] = ids[index]
        out_tokens[#out_tokens + 1] = tokens[index]
        out_offsets[#out_offsets + 1] = offsets[index]
    end
    if add_eos then
        out_ids[#out_ids + 1] = self._eos_id
        out_tokens[#out_tokens + 1] = self._pieces[self._eos_id]
        out_offsets[#out_offsets + 1] = { begin_offset = char_count, end_offset = char_count }
    end
    return { ids = out_ids, tokens = out_tokens, offsets = out_offsets, normalized = normalized }
end

function methods:encode_batch(texts, options)
    return batch_encoding.encode_batch(self, texts, options, "SentencePiece")
end

function methods:decode(ids, options)
    ids = common.normalize_id_input(ids, "SentencePiece decode")
    assert(options == nil or type(options) == "table", "SentencePiece decode options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "skip_special_tokens", "unknown SentencePiece decode option: " .. tostring(key))
    end
    assert(options.skip_special_tokens == nil or type(options.skip_special_tokens) == "boolean",
        "SentencePiece decode skip_special_tokens must be a boolean")
    local skip_special = options.skip_special_tokens == true
    local parts, byte_queue = {}, {}
    local output_length = 0
    local function append(text)
        if #text > 0 then
            parts[#parts + 1] = text
            output_length = output_length + #text
        end
    end
    local function flush_bytes()
        if #byte_queue == 0 then return end
        append(decode_bytes_replace(table.concat(byte_queue)))
        byte_queue = {}
    end
    local is_bos_ws = true
    for index = 1, #ids do
        local id = validate_id(self, ids[index])
        local piece, kind = self._pieces[id], self._types[id]
        if kind == "byte" then
            byte_queue[#byte_queue + 1] = string.char(self._byte_values[id])
        else
            flush_bytes()
            if output_length > 0 then is_bos_ws = false end
            if kind ~= "control" then
                local text = piece
                local had_bos_ws = false
                if is_bos_ws and (self._normalizer.add_dummy_prefix
                    or self._normalizer.remove_extra_whitespaces) then
                    if text:sub(1, #K_SPACE_SYMBOL) == K_SPACE_SYMBOL then
                        text = text:sub(#K_SPACE_SYMBOL + 1)
                        had_bos_ws = true
                    end
                    if self._normalizer.remove_extra_whitespaces then had_bos_ws = false end
                end
                if kind == "unknown" or id == self._unknown_id then
                    if not skip_special then append(self._trainer.unk_surface) end
                else
                    append(string.gsub(text, K_SPACE_SYMBOL, " "))
                end
                if had_bos_ws or output_length > 0 then is_bos_ws = false end
            end
        end
    end
    flush_bytes()
    local decoded = table.concat(parts)
    if self._denormalizer ~= nil then
        decoded = normalize_text(self._denormalizer, decoded)
    end
    return decoded
end

function methods:decode_batch(id_lists, options)
    id_lists = common.normalize_id_batch(id_lists, "SentencePiece decode_batch")
    local result = {}
    for index = 1, #id_lists do result[index] = self:decode(id_lists[index], options) end
    return result
end

methods.batch_decode = methods.decode_batch

function methods:serialized_model_proto()
    return writer.serialize(self:state_dict())
end

function methods:save_model(path, options)
    writer.save_model(path, self:state_dict(), options)
    return self
end

function methods:save_vocab(path, options)
    writer.save_vocab(path, self:state_dict(), options)
    return self
end

function methods:token_to_id(token)
    assert(type(token) == "string", "token_to_id expects a string")
    local id = self._token_to_id[token]
    assert(id ~= nil, "token is not in vocabulary: " .. token)
    return id
end

function methods:id_to_token(id)
    validate_id(self, id)
    return self._pieces[id]
end

function methods:vocab_size() return #self._pieces end

function methods:get_vocab()
    local result = {}
    for token, id in pairs(self._token_to_id) do result[token] = id end
    return result
end

function methods:tokenize_batch(texts, options)
    assert(type(texts) == "table", "SentencePiece tokenize_batch expects a text array")
    local result = {}
    for index = 1, #texts do
        assert(type(texts[index]) == "string", "SentencePiece tokenize_batch texts must be strings")
        result[index] = self:tokenize(texts[index], options)
    end
    return result
end

function methods:convert_tokens_to_ids(tokens)
    assert(type(tokens) == "table", "convert_tokens_to_ids expects a token array")
    local ids = {}
    for index = 1, #tokens do
        local token = tokens[index]
        assert(type(token) == "string", "convert_tokens_to_ids expects token strings")
        local id = self._token_to_id[token]
        if id == nil then
            assert(self._unknown_id ~= nil,
                "token is not in vocabulary and unk piece is missing: " .. token)
            id = self._unknown_id
        end
        ids[index] = id
    end
    return ids
end

function methods:convert_ids_to_tokens(ids)
    ids = common.normalize_id_input(ids, "convert_ids_to_tokens")
    local tokens = {}
    for index = 1, #ids do tokens[index] = self:id_to_token(ids[index]) end
    return tokens
end

function methods:piece_score(id)
    validate_id(self, id)
    return self._scores[id]
end

function methods:is_normal(id) return self._types[validate_id(self, id)] == "normal" end
function methods:is_unknown(id) return self._types[validate_id(self, id)] == "unknown" end
function methods:is_control(id) return self._types[validate_id(self, id)] == "control" end
function methods:is_user_defined(id) return self._types[validate_id(self, id)] == "user_defined" end
function methods:is_byte(id) return self._types[validate_id(self, id)] == "byte" end
function methods:is_unused(id) return self._types[validate_id(self, id)] == "unused" end

function methods:unk_id() return self._unknown_id end
function methods:bos_id() return self._bos_id end
function methods:eos_id() return self._eos_id end
function methods:pad_id() return self._pad_id end

function methods:state_dict()
    local trainer = {
        model_type = self._trainer.model_type, byte_fallback = self._trainer.byte_fallback,
        treat_whitespace_as_suffix = self._trainer.treat_whitespace_as_suffix,
        unk_piece = self._trainer.unk_piece, bos_piece = self._trainer.bos_piece,
        eos_piece = self._trainer.eos_piece, pad_piece = self._trainer.pad_piece,
        unk_surface = self._trainer.unk_surface,
    }
    local normalizer = {
        name = self._normalizer.name, precompiled_charsmap = self._normalizer.precompiled_charsmap,
        add_dummy_prefix = self._normalizer.add_dummy_prefix,
        remove_extra_whitespaces = self._normalizer.remove_extra_whitespaces,
        escape_whitespaces = self._normalizer.escape_whitespaces,
        normalization_rule_tsv = self._normalizer.normalization_rule_tsv,
    }
    local result = {
        kind = "SentencePiece", format = 1, pieces = copy_strings(self._pieces),
        scores = copy_numbers(self._scores), types = copy_strings(self._types),
        trainer = trainer, normalizer = normalizer,
        add_bos_token = self._add_bos_token, add_eos_token = self._add_eos_token,
    }
    if self._denormalizer_state ~= nil then
        result.denormalizer = {
            name = self._denormalizer_state.name,
            precompiled_charsmap = self._denormalizer_state.precompiled_charsmap,
            add_dummy_prefix = self._denormalizer_state.add_dummy_prefix,
            remove_extra_whitespaces = self._denormalizer_state.remove_extra_whitespaces,
            escape_whitespaces = self._denormalizer_state.escape_whitespaces,
            normalization_rule_tsv = self._denormalizer_state.normalization_rule_tsv,
        }
    end
    return result
end

local function validate_normalizer_state(spec, label)
    assert(type(spec) == "table" and getmetatable(spec) == nil,
        "invalid SentencePiece " .. label .. " state")
    local allowed = { name = true, precompiled_charsmap = true, add_dummy_prefix = true,
        remove_extra_whitespaces = true, escape_whitespaces = true, normalization_rule_tsv = true }
    for key in pairs(spec) do
        assert(allowed[key], "unknown SentencePiece " .. label .. " state field: " .. tostring(key))
    end
    assert(type(spec.name) == "string" and type(spec.precompiled_charsmap) == "string"
        and type(spec.normalization_rule_tsv) == "string",
        "SentencePiece " .. label .. " state string fields are invalid")
    for _, name in ipairs({ "add_dummy_prefix", "remove_extra_whitespaces", "escape_whitespaces" }) do
        assert(type(spec[name]) == "boolean",
            "SentencePiece " .. label .. " state field " .. name .. " must be a boolean")
    end
    return spec
end

local function state_to_parts(saved)
    assert(type(saved) == "table" and getmetatable(saved) == nil, "invalid SentencePiece tokenizer state")
    assert(saved.kind == "SentencePiece" and saved.format == 1, "invalid SentencePiece tokenizer state")
    local allowed = { kind = true, format = true, pieces = true, scores = true, types = true,
        trainer = true, normalizer = true, denormalizer = true,
        add_bos_token = true, add_eos_token = true }
    for key in pairs(saved) do
        assert(allowed[key], "unknown SentencePiece tokenizer state field: " .. tostring(key))
    end
    assert(type(saved.add_bos_token) == "boolean" and type(saved.add_eos_token) == "boolean",
        "SentencePiece tokenizer state requires boolean add_bos_token and add_eos_token")
    local trainer = saved.trainer
    assert(type(trainer) == "table" and getmetatable(trainer) == nil, "invalid SentencePiece trainer state")
    local trainer_allowed = { model_type = true, byte_fallback = true, treat_whitespace_as_suffix = true,
        unk_piece = true, bos_piece = true, eos_piece = true, pad_piece = true, unk_surface = true }
    for key in pairs(trainer) do
        assert(trainer_allowed[key], "unknown SentencePiece trainer state field: " .. tostring(key))
    end
    local model_types = { unigram = true, bpe = true, word = true, char = true }
    assert(type(trainer.model_type) == "string" and model_types[trainer.model_type],
        "SentencePiece trainer model_type is invalid: " .. tostring(trainer.model_type))
    assert(type(trainer.byte_fallback) == "boolean" and type(trainer.treat_whitespace_as_suffix) == "boolean",
        "SentencePiece trainer state requires boolean fallback flags")
    for _, name in ipairs({ "unk_piece", "bos_piece", "eos_piece", "pad_piece", "unk_surface" }) do
        assert(type(trainer[name]) == "string", "SentencePiece trainer state field " .. name .. " must be a string")
    end
    local normalizer = validate_normalizer_state(saved.normalizer, "normalizer")
    local denormalizer = nil
    if saved.denormalizer ~= nil then
        denormalizer = validate_normalizer_state(saved.denormalizer, "denormalizer")
    end
    return {
        pieces = saved.pieces, scores = saved.scores, types = saved.types,
        trainer = trainer, normalizer = normalizer, denormalizer = denormalizer,
        add_bos_token = saved.add_bos_token, add_eos_token = saved.add_eos_token,
    }
end

function methods:prepare_load_state_dict(saved)
    local restored = build_from_parts(state_to_parts(saved))
    return function()
        for key in pairs(self) do self[key] = nil end
        for key, value in pairs(restored) do rawset(self, key, value) end
    end
end

function methods:load_state_dict(saved)
    self:prepare_load_state_dict(saved)()
    return self
end

function sentencepiece.load(path, options)
    assert(options == nil or type(options) == "table", "SentencePiece load options must be a table")
    options = options or {}
    local allowed = { add_bos_token = true, add_eos_token = true }
    for key in pairs(options) do
        assert(allowed[key], "unknown SentencePiece load option: " .. tostring(key))
    end
    assert(options.add_bos_token == nil or type(options.add_bos_token) == "boolean",
        "SentencePiece add_bos_token must be a boolean")
    assert(options.add_eos_token == nil or type(options.add_eos_token) == "boolean",
        "SentencePiece add_eos_token must be a boolean")
    local data = read_file(path)
    local parsed = parse_model_proto(data)
    local pieces, scores, types = {}, {}, {}
    for index, piece in ipairs(parsed.pieces) do
        pieces[index], scores[index], types[index] = piece.piece, piece.score, piece.type
    end
    return build_from_parts({
        pieces = pieces, scores = scores, types = types,
        trainer = parsed.trainer, normalizer = parsed.normalizer,
        denormalizer = parsed.denormalizer,
        add_bos_token = options.add_bos_token == true, add_eos_token = options.add_eos_token == true,
    })
end

function sentencepiece.from_state(saved)
    return build_from_parts(state_to_parts(saved))
end

function sentencepiece.train(texts, options)
    local state = trainer.train(texts, options)
    if options ~= nil and options.model_prefix ~= nil then
        writer.save_prefix(options.model_prefix, state,
            { include_scores = options.vocabulary_output_piece_score ~= false })
    end
    return build_from_parts(state_to_parts(state))
end

return sentencepiece
