-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- SentencePiece ModelProto / vocab serialization for Snowmoon tokenizer states.
-- Writes the subset of TrainerSpec/NormalizerSpec/DenormalizerSpec that
-- Snowmoon models carry (model type, fallback/suffix flags, special pieces,
-- normalization flags/charsmap, optional denormalizer), using protobuf wire
-- types compatible with SentencePiece v0.2.3.

local checkpoint_file = require("snowmoon.core.checkpoint_file")
local ffi = require("ffi")
local format = require("snowmoon.data.sentencepiece.format")

local writer = {}

local MODEL_TYPE_IDS = { unigram = 1, bpe = 2, word = 3, char = 4 }

local function varint(value)
    assert(type(value) == "number" and value == value and value >= 0
        and value < 2^53 and value % 1 == 0, "invalid SentencePiece protobuf varint")
    local bytes = {}
    repeat
        local byte = value % 128
        value = math.floor(value / 128)
        if value > 0 then byte = byte + 128 end
        bytes[#bytes + 1] = string.char(byte)
    until value == 0
    return table.concat(bytes)
end

local function tag(field, wire)
    return varint(field * 8 + wire)
end

local function field_varint(field, value)
    return tag(field, 0) .. varint(value)
end

local function field_bytes(field, value)
    assert(type(value) == "string", "SentencePiece protobuf string field must be a string")
    return tag(field, 2) .. varint(#value) .. value
end

local float_buffer = ffi.new("float[1]")
local function field_float(field, value)
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
        "SentencePiece protobuf float field must be finite")
    float_buffer[0] = value
    local pointer = ffi.cast("uint8_t*", float_buffer)
    local bytes = { pointer[0], pointer[1], pointer[2], pointer[3] }
    if not ffi.abi("le") then
        bytes[1], bytes[4] = bytes[4], bytes[1]
        bytes[2], bytes[3] = bytes[3], bytes[2]
    end
    return tag(field, 5) .. string.char(bytes[1], bytes[2], bytes[3], bytes[4])
end

local function validate_state(state)
    assert(type(state) == "table" and state.kind == "SentencePiece" and state.format == 1,
        "invalid SentencePiece tokenizer state")
    local pieces, scores, types = state.pieces, state.scores, state.types
    assert(type(pieces) == "table" and type(scores) == "table" and type(types) == "table",
        "SentencePiece writer requires pieces, scores, and types arrays")
    assert(#pieces > 0 and #scores == #pieces and #types == #pieces,
        "SentencePiece writer pieces, scores, and types lengths differ")
    local trainer = state.trainer
    assert(type(trainer) == "table", "SentencePiece writer requires trainer state")
    assert(MODEL_TYPE_IDS[trainer.model_type] ~= nil,
        "SentencePiece writer trainer model_type is invalid")
    assert(type(trainer.byte_fallback) == "boolean" and type(trainer.treat_whitespace_as_suffix) == "boolean",
        "SentencePiece writer trainer flags must be booleans")
    for _, name in ipairs({ "unk_piece", "bos_piece", "eos_piece", "pad_piece", "unk_surface" }) do
        assert(type(trainer[name]) == "string", "SentencePiece writer trainer " .. name .. " must be a string")
    end
    local normalizer = state.normalizer
    assert(type(normalizer) == "table", "SentencePiece writer requires normalizer state")
    for _, name in ipairs({ "add_dummy_prefix", "remove_extra_whitespaces", "escape_whitespaces" }) do
        assert(type(normalizer[name]) == "boolean",
            "SentencePiece writer normalizer " .. name .. " must be a boolean")
    end
    if state.denormalizer ~= nil then
        assert(type(state.denormalizer) == "table", "SentencePiece writer denormalizer state is invalid")
    end
    for index = 1, #pieces do
        assert(type(pieces[index]) == "string" and pieces[index] ~= "",
            "SentencePiece writer piece must be a non-empty string")
        assert(format.TYPE_IDS[types[index]] ~= nil,
            "SentencePiece writer piece type is invalid: " .. tostring(types[index]))
        assert(type(scores[index]) == "number" and scores[index] == scores[index]
            and math.abs(scores[index]) < math.huge, "SentencePiece writer piece score must be finite")
    end
end

local function encode_piece(piece, score, kind)
    return field_bytes(1, piece) .. field_float(2, score) .. field_varint(3, format.TYPE_IDS[kind])
end

local function encode_trainer(trainer, piece_count)
    return field_varint(3, MODEL_TYPE_IDS[trainer.model_type])
        .. field_varint(4, piece_count)
        .. field_varint(24, trainer.treat_whitespace_as_suffix and 1 or 0)
        .. field_varint(35, trainer.byte_fallback and 1 or 0)
        .. field_bytes(44, trainer.unk_surface)
        .. field_bytes(45, trainer.unk_piece)
        .. field_bytes(46, trainer.bos_piece)
        .. field_bytes(47, trainer.eos_piece)
        .. field_bytes(48, trainer.pad_piece)
end

local function encode_normalizer(spec)
    return field_bytes(1, spec.name or "")
        .. field_bytes(2, spec.precompiled_charsmap or "")
        .. field_varint(3, spec.add_dummy_prefix and 1 or 0)
        .. field_varint(4, spec.remove_extra_whitespaces and 1 or 0)
        .. field_varint(5, spec.escape_whitespaces and 1 or 0)
        .. field_bytes(6, spec.normalization_rule_tsv or "")
end

function writer.serialize(state)
    validate_state(state)
    local pieces = {}
    for index = 1, #state.pieces do
        pieces[index] = field_bytes(1, encode_piece(state.pieces[index],
            state.scores[index], state.types[index]))
    end
    local result = table.concat(pieces)
        .. field_bytes(2, encode_trainer(state.trainer, #state.pieces))
        .. field_bytes(3, encode_normalizer(state.normalizer))
    if state.denormalizer ~= nil then
        result = result .. field_bytes(5, encode_normalizer(state.denormalizer))
    end
    return result
end

local function format_score(score)
    if score == 0 then return 1 / score < 0 and "-0" or "0" end
    return string.format("%.6g", score)
end

function writer.vocab_text(state, options)
    validate_state(state)
    assert(options == nil or type(options) == "table", "SentencePiece vocab options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "include_scores", "unknown SentencePiece vocab option: " .. tostring(key))
    end
    local include_scores = options.include_scores
    if include_scores == nil then include_scores = true end
    assert(type(include_scores) == "boolean", "SentencePiece vocab include_scores must be a boolean")
    local lines = {}
    for index = 1, #state.pieces do
        if include_scores then
            lines[index] = state.pieces[index] .. "\t" .. format_score(state.scores[index]) .. "\n"
        else
            lines[index] = state.pieces[index] .. "\n"
        end
    end
    return table.concat(lines)
end

local function check_file_options(options)
    assert(options == nil or type(options) == "table", "SentencePiece save options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "overwrite" or key == "include_scores",
            "unknown SentencePiece save option: " .. tostring(key))
    end
    if options.overwrite ~= nil then
        assert(type(options.overwrite) == "boolean", "SentencePiece save overwrite must be a boolean")
    end
    return options
end

function writer.save_model(path, state, options)
    options = check_file_options(options)
    assert(options.include_scores == nil, "SentencePiece save_model does not accept include_scores")
    local data = writer.serialize(state)
    local destination = checkpoint_file.destination(path)
    if not options.overwrite then checkpoint_file.require_new(destination) end
    checkpoint_file.atomic_write(destination, function(file)
        assert(file:write(data))
    end, options.overwrite == true, true)
end

function writer.save_vocab(path, state, options)
    options = check_file_options(options)
    local text = writer.vocab_text(state, { include_scores = options.include_scores })
    local destination = checkpoint_file.destination(path)
    if not options.overwrite then checkpoint_file.require_new(destination) end
    checkpoint_file.atomic_write(destination, function(file)
        assert(file:write(text))
    end, options.overwrite == true, true)
end

function writer.save_prefix(prefix, state, options)
    assert(type(prefix) == "string" and prefix ~= "" and not prefix:find("\0", 1, true),
        "SentencePiece training model_prefix must be a non-empty string")
    options = options or {}
    local model_path, vocab_path = prefix .. ".model", prefix .. ".vocab"
    local model_data = writer.serialize(state)
    local vocab_data = writer.vocab_text(state, { include_scores = options.include_scores })
    local model_destination = checkpoint_file.destination(model_path)
    local vocab_destination = checkpoint_file.destination(vocab_path)
    checkpoint_file.atomic_write(model_destination, function(file)
        assert(file:write(model_data))
    end, true, true)
    checkpoint_file.atomic_write(vocab_destination, function(file)
        assert(file:write(vocab_data))
    end, true, true)
    return model_path, vocab_path
end

return writer
