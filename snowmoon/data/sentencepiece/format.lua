-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local bit = require("bit")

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
    local model_names = { [1] = "unigram", [2] = "bpe", [3] = "word", [4] = "char" }
    trainer.model_type = model_names[trainer.model_type]
    return { pieces = pieces, trainer = trainer, normalizer = normalizer,
        denormalizer = denormalizer }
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

local function normalize_with_offsets(normalizer, input)
    if input == "" then return "", {} end
    local pos, consumed = 1, 0
    if normalizer.remove_extra_whitespaces then
        while pos <= #input do
            local prefix, length = normalize_prefix(normalizer, input, pos)
            if prefix ~= " " then break end
            pos = pos + length
            consumed = consumed + length
        end
    end
    if pos > #input then return "", {} end
    local space_symbol = normalizer.escape_whitespaces and K_SPACE_SYMBOL or " "
    local output, offsets = {}, {}
    local function add_space()
        for index = 1, #space_symbol do
            output[#output + 1] = space_symbol:sub(index, index)
            offsets[#offsets + 1] = consumed
        end
    end
    if not normalizer.treat_whitespace_as_suffix and normalizer.add_dummy_prefix then add_space() end
    local previous_space = normalizer.remove_extra_whitespaces
    while pos <= #input do
        local prefix, length = normalize_prefix(normalizer, input, pos)
        if previous_space then
            while prefix:sub(1, 1) == " " do prefix = prefix:sub(2) end
        end
        if prefix ~= "" then
            for index = 1, #prefix do
                local byte = prefix:byte(index)
                if byte == 32 then
                    add_space()
                else
                    output[#output + 1] = string.char(byte)
                    offsets[#offsets + 1] = consumed
                end
            end
            previous_space = prefix:sub(-1) == " "
        end
        pos = pos + length
        consumed = consumed + length
        if not normalizer.remove_extra_whitespaces then previous_space = false end
        assert(length > 0, "SentencePiece normalizer made no progress")
    end
    if normalizer.remove_extra_whitespaces then
        while #output >= #space_symbol do
            local tail = true
            for index = 1, #space_symbol do
                if output[#output - #space_symbol + index] ~= space_symbol:sub(index, index) then
                    tail = false
                    break
                end
            end
            if not tail then break end
            local next_consumed = offsets[#offsets - #space_symbol + 1]
            for _ = 1, #space_symbol do
                table.remove(output)
                table.remove(offsets)
            end
            consumed = next_consumed
        end
    end
    if normalizer.treat_whitespace_as_suffix and normalizer.add_dummy_prefix then add_space() end
    offsets[#offsets + 1] = consumed
    return table.concat(output), offsets
end

local function normalize_text(normalizer, input)
    return (normalize_with_offsets(normalizer, input))
end

return {
    K_SPACE_SYMBOL = K_SPACE_SYMBOL, K_REPLACEMENT = K_REPLACEMENT,
    K_UNK_PENALTY = K_UNK_PENALTY, MAX_PIECE_BYTES = MAX_PIECE_BYTES,
    TYPE_NAMES = TYPE_NAMES, TYPE_IDS = TYPE_IDS,
    copy_strings = copy_strings, copy_numbers = copy_numbers,
    read_file = read_file, parse_model_proto = parse_model_proto,
    decode_utf8_at = decode_utf8_at, decode_bytes_replace = decode_bytes_replace,
    build_normalizer = build_normalizer, normalize_text = normalize_text,
    normalize_with_offsets = normalize_with_offsets,
}
