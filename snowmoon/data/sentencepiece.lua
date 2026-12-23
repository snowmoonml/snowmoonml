-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local bit = require("bit")

local sentencepiece = {}
local methods = {}

local K_SPACE_SYMBOL = "\226\150\129"
local K_REPLACEMENT = "\239\191\189"
local K_UNK_PENALTY = 10.0
local K_FLOAT32 = 4294967296
local K_FLOAT31 = 2147483648
local MAX_PIECE_BYTES = 8000
local TYPE_NAMES = { [1] = "normal", [2] = "unknown", [3] = "control",
    [4] = "user_defined", [5] = "unused", [6] = "byte" }
local TYPE_IDS = {}
for numeric, name in pairs(TYPE_NAMES) do TYPE_IDS[name] = numeric end

local function copy_strings(values)
    local result = {}
    for index = 1, #values do result[index] = values[index] end
    return result
end

local function copy_numbers(values)
    local result = {}
    for index = 1, #values do result[index] = values[index] end
    return result
end

local function read_file(path)
    assert(type(path) == "string" and path ~= "", "SentencePiece model path must be a non-empty string")
    local file, message = io.open(path, "rb")
    assert(file ~= nil, "could not read SentencePiece model: " .. path .. (message and (" (" .. message .. ")") or ""))
    local data = file:read("*a")
    file:close()
    return data
end

local function float32_value(bytes, index)
    local b1, b2, b3, b4 = bytes:byte(index, index + 3)
    local bits = b1 + b2 * 256 + b3 * 65536 + b4 * 16777216
    local sign = bits >= K_FLOAT31 and -1 or 1
    local exponent = math.floor(bits / 8388608) % 256
    local fraction = bits % 8388608
    if exponent == 0 then return sign * fraction * 2^-149 end
    if exponent == 255 then return fraction == 0 and sign * math.huge or 0 / 0 end
    return sign * (1 + fraction / 8388608) * 2^(exponent - 127)
end

local function read_u32(data, pos)
    assert(pos + 3 <= #data, "truncated SentencePiece model")
    return data:byte(pos) + data:byte(pos + 1) * 256
        + data:byte(pos + 2) * 65536 + data:byte(pos + 3) * 16777216
end

local function read_varint(data, pos, limit)
    assert(type(data) == "string", "SentencePiece protobuf data must be a string")
    local value, shift, index = 0, 1, pos
    for _ = 1, 10 do
        assert(index <= limit, "truncated SentencePiece protobuf varint")
        local byte = data:byte(index)
        index = index + 1
        value = (value + (byte % 128) * (shift % 4294967296)) % 4294967296
        if byte < 128 then return value, index end
        shift = (shift * 128) % 4294967296
    end
    error("invalid SentencePiece protobuf varint")
end

local function read_bytes(data, pos, limit)
    local length, next_pos = read_varint(data, pos, limit)
    assert(length <= limit - next_pos + 1, "truncated SentencePiece protobuf field")
    return data:sub(next_pos, next_pos + length - 1), next_pos + length
end

local function skip_field(data, pos, limit, wire)
    if wire == 0 then
        local _, next_pos = read_varint(data, pos, limit)
        return next_pos
    elseif wire == 1 then
        assert(pos + 7 <= limit, "truncated SentencePiece protobuf fixed64")
        return pos + 8
    elseif wire == 2 then
        local _, next_pos = read_bytes(data, pos, limit)
        return next_pos
    elseif wire == 5 then
        assert(pos + 3 <= limit, "truncated SentencePiece protobuf fixed32")
        return pos + 4
    end
    error("unsupported SentencePiece protobuf wire type: " .. tostring(wire))
end

local function iterate_protobuf(data, handler)
    assert(type(data) == "string", "SentencePiece protobuf data must be a string")
    local pos, limit = 1, #data
    while pos <= limit do
        local tag, next_pos = read_varint(data, pos, limit)
        local wire, field = tag % 8, math.floor(tag / 8)
        assert(field > 0, "invalid SentencePiece protobuf tag")
        pos = handler(field, wire, data, next_pos, limit) or skip_field(data, next_pos, limit, wire)
    end
    return limit + 1
end

local function parse_piece(data)
    local piece, score, kind = "", 0, 1
    local has_piece, has_score, has_type = false, false, false
    iterate_protobuf(data, function(field, wire, bytes, pos, limit)
        if field == 1 then
            assert(wire == 2, "SentencePiece piece field has wrong wire type")
            piece, pos = read_bytes(bytes, pos, limit); has_piece = true
        elseif field == 2 then
            assert(wire == 5, "SentencePiece piece score has wrong wire type")
            assert(pos + 3 <= limit, "truncated SentencePiece piece score")
            score = float32_value(bytes, pos); pos = pos + 4; has_score = true
        elseif field == 3 then
            assert(wire == 0, "SentencePiece piece type has wrong wire type")
            kind, pos = read_varint(bytes, pos, limit); has_type = true
        else
            pos = skip_field(bytes, pos, limit, wire)
        end
        return pos
    end)
    assert(has_piece and piece ~= "", "SentencePiece piece must not be empty")
    assert(TYPE_NAMES[kind] ~= nil, "SentencePiece piece has invalid type: " .. tostring(kind))
    assert(score == score and math.abs(score) < math.huge, "SentencePiece piece score must be finite")
    return { piece = piece, score = score, type = TYPE_NAMES[kind] }
end

local function parse_trainer_spec(data)
    local spec = {
        model_type = 1, byte_fallback = false, treat_whitespace_as_suffix = false,
        unk_piece = "<unk>", bos_piece = "<s>", eos_piece = "</s>", pad_piece = "<pad>",
        unk_surface = " \226\129\135 ",
    }
    iterate_protobuf(data, function(field, wire, bytes, pos, limit)
        if field == 3 then
            assert(wire == 0, "SentencePiece model_type has wrong wire type")
            spec.model_type, pos = read_varint(bytes, pos, limit)
        elseif field == 24 then
            assert(wire == 0, "SentencePiece treat_whitespace_as_suffix has wrong wire type")
            local value; value, pos = read_varint(bytes, pos, limit)
            spec.treat_whitespace_as_suffix = value ~= 0
        elseif field == 35 then
            assert(wire == 0, "SentencePiece byte_fallback has wrong wire type")
            local value; value, pos = read_varint(bytes, pos, limit)
            spec.byte_fallback = value ~= 0
        elseif field == 44 then
            assert(wire == 2, "SentencePiece unk_surface has wrong wire type")
            spec.unk_surface, pos = read_bytes(bytes, pos, limit)
        elseif field == 45 then
            assert(wire == 2, "SentencePiece unk_piece has wrong wire type")
            local value; value, pos = read_bytes(bytes, pos, limit)
            spec.unk_piece = value ~= "" and value or "<unk>"
        elseif field == 46 then
            assert(wire == 2, "SentencePiece bos_piece has wrong wire type")
            local value; value, pos = read_bytes(bytes, pos, limit)
            spec.bos_piece = value ~= "" and value or "<s>"
        elseif field == 47 then
            assert(wire == 2, "SentencePiece eos_piece has wrong wire type")
            local value; value, pos = read_bytes(bytes, pos, limit)
            spec.eos_piece = value ~= "" and value or "</s>"
        elseif field == 48 then
            assert(wire == 2, "SentencePiece pad_piece has wrong wire type")
            local value; value, pos = read_bytes(bytes, pos, limit)
            spec.pad_piece = value ~= "" and value or "<pad>"
        else
            pos = skip_field(bytes, pos, limit, wire)
        end
        return pos
    end)
    assert(spec.model_type >= 1 and spec.model_type <= 4,
        "SentencePiece model_type is invalid: " .. tostring(spec.model_type))
    return spec
end

local function parse_normalizer_spec(data)
    local spec = {
        name = "", precompiled_charsmap = "", normalization_rule_tsv = "",
        add_dummy_prefix = true, remove_extra_whitespaces = true, escape_whitespaces = true,
    }
    iterate_protobuf(data, function(field, wire, bytes, pos, limit)
        if field == 1 then
            assert(wire == 2, "SentencePiece normalizer name has wrong wire type")
            spec.name, pos = read_bytes(bytes, pos, limit)
        elseif field == 2 then
            assert(wire == 2, "SentencePiece precompiled_charsmap has wrong wire type")
            spec.precompiled_charsmap, pos = read_bytes(bytes, pos, limit)
        elseif field == 3 then
            assert(wire == 0, "SentencePiece add_dummy_prefix has wrong wire type")
            local value; value, pos = read_varint(bytes, pos, limit)
            spec.add_dummy_prefix = value ~= 0
        elseif field == 4 then
            assert(wire == 0, "SentencePiece remove_extra_whitespaces has wrong wire type")
            local value; value, pos = read_varint(bytes, pos, limit)
            spec.remove_extra_whitespaces = value ~= 0
        elseif field == 5 then
            assert(wire == 0, "SentencePiece escape_whitespaces has wrong wire type")
            local value; value, pos = read_varint(bytes, pos, limit)
            spec.escape_whitespaces = value ~= 0
        elseif field == 6 then
            assert(wire == 2, "SentencePiece normalization_rule_tsv has wrong wire type")
            spec.normalization_rule_tsv, pos = read_bytes(bytes, pos, limit)
        else
            pos = skip_field(bytes, pos, limit, wire)
        end
        return pos
    end)
    return spec
end

local function parse_model_proto(data)
    assert(type(data) == "string" and data ~= "", "SentencePiece model is empty")
    local pieces, trainer, normalizer, denormalizer = {}, nil, nil, nil
    iterate_protobuf(data, function(field, wire, bytes, pos, limit)
        if field == 1 then
            assert(wire == 2, "SentencePiece pieces field has wrong wire type")
            local content; content, pos = read_bytes(bytes, pos, limit)
            pieces[#pieces + 1] = parse_piece(content)
        elseif field == 2 then
            assert(wire == 2, "SentencePiece trainer_spec has wrong wire type")
            local content; content, pos = read_bytes(bytes, pos, limit)
            trainer = parse_trainer_spec(content)
        elseif field == 3 then
            assert(wire == 2, "SentencePiece normalizer_spec has wrong wire type")
            local content; content, pos = read_bytes(bytes, pos, limit)
            normalizer = parse_normalizer_spec(content)
        elseif field == 5 then
            assert(wire == 2, "SentencePiece denormalizer_spec has wrong wire type")
            local content; content, pos = read_bytes(bytes, pos, limit)
            denormalizer = parse_normalizer_spec(content)
        else
            pos = skip_field(bytes, pos, limit, wire)
        end
        return pos
    end)
    assert(#pieces > 0, "SentencePiece model contains no pieces")
    trainer = trainer or parse_trainer_spec("")
    normalizer = normalizer or parse_normalizer_spec("")
    if trainer.model_type ~= 1 then
        local model_names = { [2] = "BPE", [3] = "WORD", [4] = "CHAR" }
        error("SentencePiece model_type " .. (model_names[trainer.model_type] or tostring(trainer.model_type))
            .. " is not supported; only UNIGRAM models are supported")
    end
    trainer.model_type = "unigram"
    if denormalizer ~= nil and denormalizer.precompiled_charsmap ~= "" then
        error("SentencePiece denormalizer charsmap is not supported")
    end
    return { pieces = pieces, trainer = trainer, normalizer = normalizer }
end

local function decode_utf8_at(data, pos)
    local first = data:byte(pos)
    if first == nil then return "", 0, false end
    local length, codepoint, valid = 1, first, true
    if first >= 0xC2 and first <= 0xDF then
        length, codepoint = 2, first - 0xC0
    elseif first >= 0xE0 and first <= 0xEF then
        length, codepoint = 3, first - 0xE0
    elseif first >= 0xF0 and first <= 0xF4 then
        length, codepoint = 4, first - 0xF0
    elseif first >= 0x80 then
        valid = false
    end
    if valid and length > 1 then
        local minimum = length == 2 and 0x80 or (length == 3 and 0x800 or 0x10000)
        if pos + length - 1 > #data then
            valid = false
        else
            for offset = 2, length do
                local byte = data:byte(pos + offset - 1)
                if not byte or byte < 0x80 or byte > 0xBF then
                    valid = false
                    break
                end
                codepoint = codepoint * 64 + byte - 0x80
            end
            if valid and (codepoint < minimum or codepoint > 0x10FFFF
                or (codepoint >= 0xD800 and codepoint <= 0xDFFF)) then
                valid = false
            end
        end
    end
    if valid then return data:sub(pos, pos + length - 1), length, true end
    return K_REPLACEMENT, 1, false
end

local function decode_bytes_replace(bytes)
    local parts, pos = {}, 1
    while pos <= #bytes do
        local text, length = decode_utf8_at(bytes, pos)
        parts[#parts + 1] = text
        pos = pos + length
    end
    return table.concat(parts)
end

local function parse_charsmap(blob)
    if blob == "" then return nil end
    assert(#blob > 4, "SentencePiece precompiled_charsmap is truncated")
    local trie_size = read_u32(blob, 1)
    assert(trie_size >= 1024 and trie_size % 1024 == 0,
        "SentencePiece precompiled_charsmap trie size is invalid")
    assert(4 + trie_size < #blob, "SentencePiece precompiled_charsmap trie size exceeds the blob")
    local unit_count = math.floor(trie_size / 4)
    local units = {}
    for index = 0, unit_count - 1 do
        units[index] = read_u32(blob, 5 + index * 4)
    end
    local normalized = blob:sub(5 + trie_size)
    assert(#normalized > 0 and normalized:byte(#normalized) == 0,
        "SentencePiece precompiled_charsmap normalized block must be null-terminated")
    local pos = 1
    while pos <= #normalized do
        local _, length, valid = decode_utf8_at(normalized, pos)
        assert(valid, "SentencePiece precompiled_charsmap normalized block is not valid UTF-8")
        pos = pos + length
    end
    return { units = units, count = unit_count, normalized = normalized }
end

local function signed32(value)
    if value >= K_FLOAT31 then return value - K_FLOAT32 end
    return value
end

local function darts_value(unit)
    return bit.band(signed32(unit), 0x7fffffff)
end

local function darts_label(unit)
    local low = bit.band(signed32(unit), 0xFF)
    if unit >= K_FLOAT31 then return K_FLOAT31 + low end
    return low
end

local function darts_has_leaf(unit)
    return bit.band(bit.rshift(signed32(unit), 8), 1) == 1
end

local function darts_offset(unit)
    local signed = signed32(unit)
    local base = bit.rshift(signed, 10)
    local shift = bit.band(signed, 0x200) ~= 0 and 8 or 0
    local value = bit.lshift(base, shift)
    if value < 0 then value = value + K_FLOAT32 end
    return value
end

local function darts_prefix_match(charsmap, input, start)
    local units, count = charsmap.units, charsmap.count
    if count == 0 or units[0] == nil then
        error("invalid SentencePiece precompiled charsmap trie")
    end
    local node_pos = bit.bxor(0, darts_offset(units[0]))
    local longest_length, longest_value = 0, nil
    local pos = start
    while pos <= #input do
        local byte = input:byte(pos)
        if byte == 0 then break end
        node_pos = bit.bxor(node_pos, byte)
        if node_pos < 0 or node_pos >= count or units[node_pos] == nil then
            error("invalid SentencePiece precompiled charsmap trie")
        end
        local unit = units[node_pos]
        if darts_label(unit) ~= byte then break end
        node_pos = bit.bxor(node_pos, darts_offset(unit))
        if darts_has_leaf(unit) then
            if node_pos < 0 or node_pos >= count or units[node_pos] == nil then
                error("invalid SentencePiece precompiled charsmap trie")
            end
            longest_length = pos - start + 1
            longest_value = darts_value(units[node_pos])
        end
        pos = pos + 1
    end
    return longest_length, longest_value
end

local function build_normalizer(spec, trainer, user_pieces)
    local charsmap = parse_charsmap(spec.precompiled_charsmap)
    local sorted_user = copy_strings(user_pieces)
    table.sort(sorted_user, function(left, right)
        if #left ~= #right then return #left > #right end
        return left < right
    end)
    return {
        name = spec.name,
        precompiled_charsmap = spec.precompiled_charsmap,
        add_dummy_prefix = spec.add_dummy_prefix,
        remove_extra_whitespaces = spec.remove_extra_whitespaces,
        escape_whitespaces = spec.escape_whitespaces,
        normalization_rule_tsv = spec.normalization_rule_tsv or "",
        treat_whitespace_as_suffix = trainer.treat_whitespace_as_suffix == true,
        charsmap = charsmap,
        user_pieces = sorted_user,
    }
end

local function normalize_prefix(normalizer, input, pos)
    for _, piece in ipairs(normalizer.user_pieces) do
        if input:sub(pos, pos + #piece - 1) == piece then return piece, #piece end
    end
    if normalizer.charsmap then
        local longest_length, longest_value = darts_prefix_match(normalizer.charsmap, input, pos)
        if longest_length > 0 and longest_value < #normalizer.charsmap.normalized then
            local stop = normalizer.charsmap.normalized:find("\0", longest_value + 1, true)
            if stop ~= nil then
                return normalizer.charsmap.normalized:sub(longest_value + 1, stop - 1), longest_length
            end
        end
    end
    local text, length = decode_utf8_at(input, pos)
    return text, length
end

local function normalize_text(normalizer, input)
    if input == "" then return "" end
    local pos = 1
    if normalizer.remove_extra_whitespaces then
        while pos <= #input do
            local prefix, consumed = normalize_prefix(normalizer, input, pos)
            if prefix ~= " " then break end
            pos = pos + consumed
        end
    end
    if pos > #input then return "" end
    local space_symbol = normalizer.escape_whitespaces and K_SPACE_SYMBOL or " "
    local output = {}
    local function add_space() output[#output + 1] = space_symbol end
    if not normalizer.treat_whitespace_as_suffix and normalizer.add_dummy_prefix then add_space() end
    local previous_space = normalizer.remove_extra_whitespaces
    while pos <= #input do
        local prefix, consumed = normalize_prefix(normalizer, input, pos)
        if previous_space then
            while prefix:sub(1, 1) == " " do prefix = prefix:sub(2) end
        end
        if prefix ~= "" then
            for index = 1, #prefix do
                local byte = prefix:byte(index)
                if byte == 32 then add_space() else output[#output + 1] = string.char(byte) end
            end
            previous_space = prefix:sub(-1) == " "
        end
        pos = pos + consumed
        if not normalizer.remove_extra_whitespaces then previous_space = false end
        assert(consumed > 0, "SentencePiece normalizer made no progress")
    end
    local result = table.concat(output)
    if normalizer.remove_extra_whitespaces then
        while #result >= #space_symbol and result:sub(-#space_symbol) == space_symbol do
            result = result:sub(1, #result - #space_symbol)
        end
    end
    if normalizer.treat_whitespace_as_suffix and normalizer.add_dummy_prefix then
        result = result .. space_symbol
    end
    return result
end

local function make_trie()
    return { children = {} }
end

local function trie_insert(trie, piece, id)
    local node = trie
    for index = 1, #piece do
        local byte = piece:byte(index)
        local child = node.children[byte]
        if child == nil then
            child = { children = {} }
            node.children[byte] = child
        end
        node = child
    end
    node.id = id
end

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
    assert(trainer.model_type == nil or trainer.model_type == "unigram",
        "SentencePiece only supports UNIGRAM models")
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
    assert(min_score ~= nil, "SentencePiece model has no normal pieces")
    if trainer.byte_fallback == true then
        for byte = 0, 255 do
            assert(byte_ids[byte + 1] ~= nil,
                "SentencePiece byte_fallback requires all 256 byte pieces")
        end
    end
    if unknown_id == nil and trainer.byte_fallback ~= true then
        error("SentencePiece unk is not defined")
    end
    local trie = make_trie()
    for index = 1, count do
        if not null_skipped[index] then
            local kind = type_by_id[index]
            if kind == "normal" or kind == "user_defined" then
                trie_insert(trie, piece_by_id[index], index)
            end
        end
    end
    local normalizer = build_normalizer(normalizer_spec, trainer, user_pieces)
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
        _trie = trie, _normalizer = normalizer,
        _trainer = {
            model_type = "unigram", byte_fallback = trainer.byte_fallback == true,
            treat_whitespace_as_suffix = trainer.treat_whitespace_as_suffix == true,
            unk_piece = trainer.unk_piece or "<unk>", bos_piece = trainer.bos_piece or "<s>",
            eos_piece = trainer.eos_piece or "</s>", pad_piece = trainer.pad_piece or "<pad>",
            unk_surface = trainer.unk_surface or " \226\129\135 ",
        },
        _bos_id = bos_id, _eos_id = eos_id, _pad_id = pad_id,
        _add_bos_token = add_bos, _add_eos_token = add_eos,
    }, { __index = methods })
end

local function run_unigram(self, normalized)
    if normalized == "" then return {} end
    local size = #normalized
    local best = {}
    best[0] = { score = 0, start = -1, id = nil }
    local unk_score = self._min_score - K_UNK_PENALTY
    local starts_at = 0
    while starts_at < size do
        local _, char_length, valid = decode_utf8_at(normalized, starts_at + 1)
        if not valid or char_length == 0 then char_length = 1 end
        local base_score = best[starts_at] and best[starts_at].score or 0
        local has_single = false
        local node = self._trie
        local pos = starts_at + 1
        while pos <= size do
            local child = node.children[normalized:byte(pos)]
            if child == nil then break end
            node = child
            if node.id ~= nil then
                local id = node.id
                local length = pos - starts_at
                local score = self._types[id] == "user_defined" and (0.1 * (length - 1)) or self._scores[id]
                local candidate = score + base_score
                local target = best[pos]
                if target == nil then
                    best[pos] = { score = candidate, start = starts_at, id = id }
                elseif candidate > target.score then
                    target.score, target.start, target.id = candidate, starts_at, id
                end
                if length == char_length then has_single = true end
            end
            pos = pos + 1
        end
        if not has_single then
            local end_pos = starts_at + char_length
            local candidate = unk_score + base_score
            local target = best[end_pos]
            if target == nil then
                best[end_pos] = { score = candidate, start = starts_at, id = self._unknown_id }
            elseif candidate > target.score then
                target.score, target.start, target.id = candidate, starts_at, self._unknown_id
            end
        end
        starts_at = starts_at + char_length
    end
    local reversed = {}
    local end_pos = size
    local steps = 0
    while end_pos > 0 do
        local node = best[end_pos]
        assert(node ~= nil and node.start ~= nil and node.start >= 0 and node.start < end_pos,
            "SentencePiece Viterbi backtrace failed")
        reversed[#reversed + 1] = { piece = normalized:sub(node.start + 1, end_pos), id = node.id }
        end_pos = node.start
        steps = steps + 1
        assert(steps <= size + 1, "SentencePiece Viterbi cycle")
    end
    local result = {}
    for index = #reversed, 1, -1 do result[#result + 1] = reversed[index] end
    return result
end

local function encode_content(self, text)
    local normalized = normalize_text(self._normalizer, text)
    local result = run_unigram(self, normalized)
    local ids, tokens = {}, {}
    local previous_unknown = false
    for _, item in ipairs(result) do
        local id = item.id
        local kind = id ~= nil and self._types[id] or nil
        local is_unknown = id == nil or kind == "unknown" or id == self._unknown_id
        if is_unknown and self._byte_fallback then
            for pos = 1, #item.piece do
                local byte = item.piece:byte(pos)
                local byte_id = assert(self._byte_ids[byte + 1], "SentencePiece byte piece is missing")
                ids[#ids + 1] = byte_id
                tokens[#tokens + 1] = self._pieces[byte_id]
            end
        elseif is_unknown then
            if not previous_unknown then
                if self._unknown_id ~= nil then ids[#ids + 1] = self._unknown_id end
                tokens[#tokens + 1] = item.piece
            else
                tokens[#tokens] = tokens[#tokens] .. item.piece
            end
        else
            ids[#ids + 1] = id
            tokens[#tokens + 1] = self._pieces[id]
        end
        previous_unknown = is_unknown
    end
    return ids, tokens, normalized
end

local function validate_id(self, id)
    assert(type(id) == "number" and id >= 1 and id <= #self._pieces and id % 1 == 0,
        "token id is out of range")
    return id
end

function methods:tokenize(text)
    assert(type(text) == "string", "SentencePiece tokenize expects a string")
    local _, tokens = encode_content(self, text)
    return tokens
end

function methods:normalize(text)
    assert(type(text) == "string", "SentencePiece normalize expects a string")
    return normalize_text(self._normalizer, text)
end

function methods:encode(text, options)
    assert(type(text) == "string", "SentencePiece encode expects a string")
    local allowed = { add_special_tokens = true, max_length = true, truncation = true,
        add_bos = true, add_eos = true }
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
    local add_special = options.add_special_tokens ~= false
    local add_bos = options.add_bos
    if add_bos == nil then add_bos = add_special and self._add_bos_token end
    local add_eos = options.add_eos
    if add_eos == nil then add_eos = add_special and self._add_eos_token end
    if add_bos then assert(self._bos_id ~= nil, "SentencePiece bos_token is not in vocabulary") end
    if add_eos then assert(self._eos_id ~= nil, "SentencePiece eos_token is not in vocabulary") end
    local ids = encode_content(self, text)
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

function methods:encode_batch(texts, options)
    assert(type(texts) == "table", "SentencePiece encode_batch expects a text array")
    local result = {}
    for index = 1, #texts do result[index] = self:encode(texts[index], options) end
    return result
end

function methods:decode(ids, options)
    assert(type(ids) == "table", "SentencePiece decode expects an ID array")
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
    return table.concat(parts)
end

function methods:decode_batch(id_lists, options)
    assert(type(id_lists) == "table", "SentencePiece decode_batch expects an ID array array")
    local result = {}
    for index = 1, #id_lists do result[index] = self:decode(id_lists[index], options) end
    return result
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
    assert(type(ids) == "table", "convert_ids_to_tokens expects an ID array")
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
        model_type = "unigram", byte_fallback = self._trainer.byte_fallback,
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
    return {
        kind = "SentencePiece", format = 1, pieces = copy_strings(self._pieces),
        scores = copy_numbers(self._scores), types = copy_strings(self._types),
        trainer = trainer, normalizer = normalizer,
        add_bos_token = self._add_bos_token, add_eos_token = self._add_eos_token,
    }
end

local function state_to_parts(saved)
    assert(type(saved) == "table" and getmetatable(saved) == nil, "invalid SentencePiece tokenizer state")
    assert(saved.kind == "SentencePiece" and saved.format == 1, "invalid SentencePiece tokenizer state")
    local allowed = { kind = true, format = true, pieces = true, scores = true, types = true,
        trainer = true, normalizer = true, add_bos_token = true, add_eos_token = true }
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
    assert(trainer.model_type == "unigram", "SentencePiece only supports UNIGRAM models")
    assert(type(trainer.byte_fallback) == "boolean" and type(trainer.treat_whitespace_as_suffix) == "boolean",
        "SentencePiece trainer state requires boolean fallback flags")
    for _, name in ipairs({ "unk_piece", "bos_piece", "eos_piece", "pad_piece", "unk_surface" }) do
        assert(type(trainer[name]) == "string", "SentencePiece trainer state field " .. name .. " must be a string")
    end
    local normalizer = saved.normalizer
    assert(type(normalizer) == "table" and getmetatable(normalizer) == nil, "invalid SentencePiece normalizer state")
    local normalizer_allowed = { name = true, precompiled_charsmap = true, add_dummy_prefix = true,
        remove_extra_whitespaces = true, escape_whitespaces = true, normalization_rule_tsv = true }
    for key in pairs(normalizer) do
        assert(normalizer_allowed[key], "unknown SentencePiece normalizer state field: " .. tostring(key))
    end
    assert(type(normalizer.name) == "string" and type(normalizer.precompiled_charsmap) == "string"
        and type(normalizer.normalization_rule_tsv) == "string",
        "SentencePiece normalizer state string fields are invalid")
    for _, name in ipairs({ "add_dummy_prefix", "remove_extra_whitespaces", "escape_whitespaces" }) do
        assert(type(normalizer[name]) == "boolean",
            "SentencePiece normalizer state field " .. name .. " must be a boolean")
    end
    return {
        pieces = saved.pieces, scores = saved.scores, types = saved.types,
        trainer = trainer, normalizer = normalizer,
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
        add_bos_token = options.add_bos_token == true, add_eos_token = options.add_eos_token == true,
    })
end

function sentencepiece.from_state(saved)
    return build_from_parts(state_to_parts(saved))
end

return sentencepiece
