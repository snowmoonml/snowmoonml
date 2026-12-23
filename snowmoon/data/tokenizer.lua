-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local devices = require("snowmoon.core.device")
local tensor = require("snowmoon.core.tensor")

local tokenizer = {}
local methods_bpe = {}
local methods_wordpiece = {}

local function utf8_encode(cp)
    if cp < 0x80 then return string.char(cp) end
    if cp < 0x800 then return string.char(0xC0 + math.floor(cp / 64), 0x80 + cp % 64) end
    if cp < 0x10000 then
        return string.char(0xE0 + math.floor(cp / 4096), 0x80 + math.floor(cp / 64) % 64, 0x80 + cp % 64)
    end
    if cp <= 0x10FFFF then
        return string.char(0xF0 + math.floor(cp / 262144), 0x80 + math.floor(cp / 4096) % 64,
            0x80 + math.floor(cp / 64) % 64, 0x80 + cp % 64)
    end
    return string.char(0xEF, 0xBF, 0xBD)
end

local function utf8_decode(text)
    local chars, index = {}, 1
    while index <= #text do
        local first = text:byte(index)
        local length, cp, valid = 1, first, true
        if first >= 0xC2 and first <= 0xDF then length, cp = 2, first - 0xC0
        elseif first >= 0xE0 and first <= 0xEF then length, cp = 3, first - 0xE0
        elseif first >= 0xF0 and first <= 0xF4 then length, cp = 4, first - 0xF0
        elseif first >= 0x80 then valid = false end
        if valid and length > 1 then
            local minimum = length == 2 and 0x80 or (length == 3 and 0x800 or 0x10000)
            if index + length - 1 > #text then valid = false else
                for offset = 2, length do
                    local continuation = text:byte(index + offset - 1)
                    if not continuation or continuation < 0x80 or continuation > 0xBF then
                        valid = false
                        break
                    end
                    cp = cp * 64 + continuation - 0x80
                end
                if valid and (cp < minimum or cp > 0x10FFFF or (cp >= 0xD800 and cp <= 0xDFFF)) then
                    valid = false
                end
            end
        end
        if valid then
            chars[#chars + 1] = { cp = cp, start = index, stop = index + length - 1,
                text = text:sub(index, index + length - 1) }
            index = index + length
        else
            chars[#chars + 1] = { cp = 0xFFFD, start = index, stop = index, text = text:sub(index, index), invalid = true }
            index = index + 1
        end
    end
    return chars
end

local function utf8_transform(text, fn)
    local chars, parts = utf8_decode(text), {}
    for index, char in ipairs(chars) do
        local mapped = fn(char.cp)
        parts[index] = mapped == char.cp and char.text or utf8_encode(mapped)
    end
    return table.concat(parts)
end

local function lower_cp(cp)
    if cp >= 65 and cp <= 90 then return cp + 32 end
    if cp >= 0xC0 and cp <= 0xD6 then return cp + 32 end
    if cp >= 0xD8 and cp <= 0xDE then return cp + 32 end
    if cp >= 0x391 and cp <= 0x3A9 and cp ~= 0x3A2 then return cp + 32 end
    if cp == 0x0386 then return 0x03AC end
    if cp >= 0x0388 and cp <= 0x038A then return cp + 37 end
    if cp == 0x038C then return 0x03CC end
    if cp == 0x038E or cp == 0x038F then return cp + 63 end
    if cp == 0x03AA or cp == 0x03AB then return cp + 32 end
    if cp >= 0x400 and cp <= 0x40F then return cp + 80 end
    if cp >= 0x410 and cp <= 0x42F then return cp + 32 end
    return cp
end

local function utf8_lower(text) return utf8_transform(text, lower_cp) end

local function normalize_bytes(raw)
    local parts = {}
    for index, char in ipairs(utf8_decode(raw)) do
        parts[index] = char.invalid and utf8_encode(0xFFFD) or char.text
    end
    return table.concat(parts)
end

local accent_map = {}
local function add_accents(base, variants)
    for _, char in ipairs(utf8_decode(variants)) do accent_map[char.cp] = base end
end
add_accents("a", "àáâãäåāăą"); add_accents("A", "ÀÁÂÃÄÅĀĂĄ")
add_accents("c", "çćĉċč"); add_accents("C", "ÇĆĈĊČ")
add_accents("d", "ďđ"); add_accents("D", "ĎĐ")
add_accents("e", "èéêëēĕėęě"); add_accents("E", "ÈÉÊËĒĔĖĘĚ")
add_accents("g", "ĝğġģ"); add_accents("G", "ĜĞĠĢ")
add_accents("h", "ĥħ"); add_accents("H", "ĤĦ")
add_accents("i", "ìíîïĩīĭįı"); add_accents("I", "ÌÍÎÏĨĪĬĮİ")
add_accents("j", "ĵ"); add_accents("J", "Ĵ")
add_accents("k", "ķ"); add_accents("K", "Ķ")
add_accents("l", "ĺļľŀł"); add_accents("L", "ĹĻĽĿŁ")
add_accents("n", "ñńņňŉ"); add_accents("N", "ÑŃŅŇ")
add_accents("o", "òóôõöøōŏő"); add_accents("O", "ÒÓÔÕÖØŌŎŐ")
add_accents("r", "ŕŗř"); add_accents("R", "ŔŖŘ")
add_accents("s", "śŝşš"); add_accents("S", "ŚŜŞŠ")
add_accents("t", "ţťŧ"); add_accents("T", "ŢŤŦ")
add_accents("u", "ùúûüũūŭůűų"); add_accents("U", "ÙÚÛÜŨŪŬŮŰŲ")
add_accents("w", "ŵ"); add_accents("W", "Ŵ")
add_accents("y", "ýÿŷ"); add_accents("Y", "ÝŸŶ")
add_accents("z", "źżž"); add_accents("Z", "ŹŻŽ")
-- Common Greek and Cyrillic decompositions used by Unicode NFD accent stripping.
add_accents("α", "άϊΐ"); add_accents("Α", "ΆΪ")
add_accents("ε", "έ"); add_accents("Ε", "Έ")
add_accents("η", "ή"); add_accents("Η", "Ή")
add_accents("ι", "ίϊΐ"); add_accents("Ι", "ΊΪ")
add_accents("ο", "ό"); add_accents("Ο", "Ό")
add_accents("υ", "ύϋΰ"); add_accents("Υ", "ΎΫ")
add_accents("ω", "ώ"); add_accents("Ω", "Ώ")
add_accents("е", "ё"); add_accents("Е", "Ё")
add_accents("и", "й"); add_accents("И", "Й")
add_accents("у", "ў"); add_accents("У", "Ў")

local function is_combining_mark(cp)
    return (cp >= 0x0300 and cp <= 0x036F) or (cp >= 0x1AB0 and cp <= 0x1AFF)
        or (cp >= 0x1DC0 and cp <= 0x1DFF) or (cp >= 0x20D0 and cp <= 0x20FF) or (cp >= 0xFE20 and cp <= 0xFE2F)
end

local function strip_accents(text)
    local chars, parts = utf8_decode(text), {}
    for _, char in ipairs(chars) do
        local cp = char.cp
        if not is_combining_mark(cp) then parts[#parts + 1] = accent_map[cp] or char.text end
    end
    return table.concat(parts)
end

local function in_ranges(cp, ranges)
    for _, range in ipairs(ranges) do
        if cp >= range[1] and cp <= range[2] then return true end
    end
    return false
end

local function is_whitespace(cp)
    return cp == 0x20 or (cp >= 0x09 and cp <= 0x0D) or cp == 0x85 or cp == 0xA0 or cp == 0x1680
        or (cp >= 0x2000 and cp <= 0x200A) or cp == 0x2028 or cp == 0x2029 or cp == 0x202F
        or cp == 0x205F or cp == 0x3000
end

local function is_control(cp)
    if cp == 0x09 or cp == 0x0A or cp == 0x0D then return false end
    if (cp >= 0 and cp <= 0x1F) or (cp >= 0x7F and cp <= 0x9F) then return true end
    return (cp >= 0x200B and cp <= 0x200F) or (cp >= 0x202A and cp <= 0x202E)
        or (cp >= 0x2060 and cp <= 0x2064) or cp == 0xFEFF
end

local letter_ranges = {
    { 0xAA, 0xAA }, { 0xB5, 0xB5 }, { 0xBA, 0xBA }, { 0xC0, 0xD6 }, { 0xD8, 0xF6 }, { 0xF8, 0x2FF },
    { 0x370, 0x3FF }, { 0x400, 0x52F }, { 0x531, 0x587 }, { 0x5D0, 0x5F2 }, { 0x620, 0x6FF },
    { 0x710, 0x74F }, { 0x780, 0x7BF }, { 0x900, 0xDFF }, { 0xE01, 0xE7F }, { 0xE81, 0xEDF },
    { 0xF00, 0xFFF }, { 0x1000, 0x109F }, { 0x10A0, 0x10FF }, { 0x1100, 0x11FF }, { 0x1200, 0x137F },
    { 0x13A0, 0x13FF }, { 0x1401, 0x167F }, { 0x1681, 0x169A }, { 0x16A0, 0x16EA }, { 0x1700, 0x17FF },
    { 0x1800, 0x18AF }, { 0x1E00, 0x1FFF }, { 0x2C00, 0x2CEF }, { 0x2D00, 0x2D2F }, { 0x2E80, 0x2EFF },
    { 0x3005, 0x3006 }, { 0x3031, 0x3035 }, { 0x3041, 0x309F }, { 0x30A1, 0x30FF }, { 0x3105, 0x312D },
    { 0x3131, 0x318E }, { 0x31A0, 0x31FF }, { 0x3400, 0x4DBF }, { 0x4E00, 0x9FFF }, { 0xA000, 0xA48F },
    { 0xA4D0, 0xA60C }, { 0xA640, 0xA69D }, { 0xA722, 0xA7FF }, { 0xA800, 0xA8FF }, { 0xA900, 0xA97C },
    { 0xA984, 0xA9DF }, { 0xAA00, 0xAAFF }, { 0xAB30, 0xABBF }, { 0xAC00, 0xD7A3 }, { 0xF900, 0xFAFF },
    { 0xFB00, 0xFDFF }, { 0xFE70, 0xFEFF }, { 0xFF21, 0xFF3A }, { 0xFF41, 0xFF5A }, { 0xFF66, 0xFFDC },
    { 0x10000, 0x1F1FF }, { 0x20000, 0x2FA1F }
}

local number_ranges = {
    { 0x30, 0x39 }, { 0x660, 0x669 }, { 0x6F0, 0x6F9 }, { 0x966, 0x96F }, { 0x9E6, 0x9EF },
    { 0xA66, 0xA6F }, { 0xAE6, 0xAEF }, { 0xB66, 0xB6F }, { 0xBE6, 0xBEF }, { 0xC66, 0xC6F },
    { 0xCE6, 0xCEF }, { 0xD66, 0xD6F }, { 0xE50, 0xE59 }, { 0xED0, 0xED9 }, { 0xF20, 0xF29 },
    { 0x1040, 0x1049 }, { 0x17E0, 0x17E9 }, { 0x1810, 0x1819 }, { 0x1946, 0x194F }, { 0x19D0, 0x19D9 },
    { 0x1A80, 0x1A99 }, { 0x1B50, 0x1B59 }, { 0x1BB0, 0x1BB9 }, { 0x1C40, 0x1C59 }, { 0xA620, 0xA629 },
    { 0xA8D0, 0xA8D9 }, { 0xA900, 0xA909 }, { 0xA9D0, 0xA9D9 }, { 0xA9F0, 0xA9F9 }, { 0xAA50, 0xAA59 },
    { 0xABF0, 0xABF9 }, { 0xFF10, 0xFF19 }, { 0x1D7CE, 0x1D7FF }
}

local punctuation_ranges = {
    { 0x21, 0x2F }, { 0x3A, 0x40 }, { 0x5B, 0x60 }, { 0x7B, 0x7E }, { 0xA1, 0xA1 }, { 0xA7, 0xA7 },
    { 0xAB, 0xAB }, { 0xB6, 0xB7 }, { 0xBB, 0xBB }, { 0xBF, 0xBF }, { 0x2010, 0x2027 }, { 0x2030, 0x205E },
    { 0x3001, 0x3003 }, { 0x3008, 0x3030 }, { 0x303D, 0x303D }, { 0x30FB, 0x30FB }, { 0xFF01, 0xFF0F },
    { 0xFF1A, 0xFF20 }, { 0xFF3B, 0xFF40 }, { 0xFF5B, 0xFF65 }, { 0xFFE0, 0xFFEE }
}

local function is_letter(cp)
    return (cp >= 65 and cp <= 90) or (cp >= 97 and cp <= 122) or in_ranges(cp, letter_ranges)
end
local function is_number(cp) return in_ranges(cp, number_ranges) end
local function is_punctuation(cp) return in_ranges(cp, punctuation_ranges) end
local function is_chinese_char(cp)
    return (cp >= 0x4E00 and cp <= 0x9FFF) or (cp >= 0x3400 and cp <= 0x4DBF) or (cp >= 0x20000 and cp <= 0x2A6DF)
        or (cp >= 0x2A700 and cp <= 0x2B73F) or (cp >= 0x2B740 and cp <= 0x2B81F)
        or (cp >= 0x2B820 and cp <= 0x2CEAF) or (cp >= 0xF900 and cp <= 0xFAFF) or (cp >= 0x2F800 and cp <= 0x2FA1F)
end

local function char_class(cp)
    if is_whitespace(cp) then return "space" end
    if is_letter(cp) then return "letter" end
    if is_number(cp) then return "number" end
    return "other"
end

local byte_to_char, cp_to_byte
local function build_byte_tables()
    if byte_to_char then return end
    byte_to_char, cp_to_byte = {}, {}
    local bytes, allowed = {}, {}
    for byte = 33, 126 do bytes[#bytes + 1] = byte end
    for byte = 161, 172 do bytes[#bytes + 1] = byte end
    for byte = 174, 255 do bytes[#bytes + 1] = byte end
    for _, byte in ipairs(bytes) do allowed[byte] = true end
    local codepoints = {}
    for index, byte in ipairs(bytes) do codepoints[index] = byte end
    local next_cp = 0
    for byte = 0, 255 do
        if not allowed[byte] then
            bytes[#bytes + 1] = byte
            codepoints[#codepoints + 1] = 256 + next_cp
            next_cp = next_cp + 1
        end
    end
    for index, byte in ipairs(bytes) do
        local cp = codepoints[index]
        byte_to_char[byte] = utf8_encode(cp)
        cp_to_byte[cp] = byte
    end
end

local function byte_level_symbols(chunk)
    build_byte_tables()
    local symbols = {}
    for index = 1, #chunk do symbols[index] = byte_to_char[chunk:byte(index)] end
    return symbols
end

local function utf8_char_symbols(chunk)
    local symbols = {}
    for _, char in ipairs(utf8_decode(chunk)) do symbols[#symbols + 1] = char.text end
    return symbols
end

local function pretokenize_chunks(text, options)
    if options.add_prefix_space and text ~= "" and not is_whitespace(text:byte(1)) then text = " " .. text end
    local chars = utf8_decode(text)
    local chunks, index = {}, 1
    local contractions = { "re", "ve", "ll", "s", "t", "m", "d" }
    local function append(first_index, last_index)
        chunks[#chunks + 1] = text:sub(chars[first_index].start, chars[last_index].stop)
    end
    while index <= #chars do
        local cp = chars[index].cp
        local contraction = nil
        if cp == 0x27 then
            for _, suffix in ipairs(contractions) do
                local matched = index + #suffix <= #chars
                if matched then
                    for offset = 1, #suffix do
                        if chars[index + offset].cp ~= suffix:byte(offset) then matched = false break end
                    end
                end
                if matched then contraction = suffix break end
            end
        end
        if contraction then
            append(index, index + #contraction)
            index = index + #contraction + 1
        else
            local cursor, leading_space = index, false
            if cp == 0x20 and index < #chars and char_class(chars[index + 1].cp) ~= "space" then
                leading_space, cursor = true, index + 1
            end
            local class = char_class(chars[cursor].cp)
            if class ~= "space" then
                local last = cursor
                while last + 1 <= #chars and char_class(chars[last + 1].cp) == class do last = last + 1 end
                append(index, last)
                index = last + 1
            else
                local last = cursor
                while last + 1 <= #chars and char_class(chars[last + 1].cp) == "space" do last = last + 1 end
                local run_length = leading_space and (last - index + 1) or (last - cursor + 1)
                if last < #chars and run_length >= 2 then
                    append(index, last - 1)
                    index = last
                else
                    append(index, last)
                    index = last + 1
                end
            end
        end
    end
    return chunks
end

local function check_options(options, allowed, name)
    if options == nil then return {} end
    assert(type(options) == "table", name .. " options must be a table")
    for key in pairs(options) do
        assert(allowed[key], "unknown " .. name .. " option: " .. tostring(key))
    end
    return options
end

local function default(value, fallback)
    if value == nil then return fallback end
    return value
end

local function optional(value, fallback)
    if value == false then return nil end
    if value == nil then return fallback end
    return value
end

local function copy_strings(values)
    local result = {}
    if values ~= nil then for index = 1, #values do result[index] = values[index] end end
    return result
end

local function copy_pairs(pairs)
    local result = {}
    for index = 1, #pairs do result[index] = { pairs[index][1], pairs[index][2] } end
    return result
end

local function build_wordpiece_view(text, do_lower, strip, chinese)
    local parts, starts, stops = {}, {}, {}
    local function append(piece, raw_start, raw_stop)
        if piece == "" then return end
        parts[#parts + 1] = piece
        for _ = 1, #piece do
            starts[#starts + 1] = raw_start
            stops[#stops + 1] = raw_stop
        end
    end
    for _, char in ipairs(utf8_decode(text)) do
        local cp = char.cp
        if not char.invalid and cp ~= 0 and cp ~= 0xFFFD and not is_control(cp) then
            if is_whitespace(cp) then
                append(" ", char.start, char.stop)
            else
                local original = cp
                if do_lower then cp = lower_cp(cp) end
                local piece
                if strip then
                    if is_combining_mark(cp) then
                        piece = ""
                    else
                        piece = accent_map[cp] or utf8_encode(cp)
                    end
                else
                    piece = utf8_encode(cp)
                end
                if piece ~= "" then
                    if chinese and is_chinese_char(original) then
                        append(" ", char.start, char.start)
                        append(piece, char.start, char.stop)
                        append(" ", char.stop, char.stop)
                    else
                        append(piece, char.start, char.stop)
                    end
                end
            end
        end
    end
    return { text = table.concat(parts), starts = starts, stops = stops, identity = false }
end

local function normalize_wordpiece_literal(text, do_lower, strip, chinese)
    return build_wordpiece_view(text, do_lower, strip, chinese).text
end

local function previous_codepoint(text, position)
    if position <= 1 then return nil end
    local stop = position - 1
    local start = stop
    while start > 1 do
        local byte = text:byte(start)
        if byte < 0x80 or byte >= 0xC0 then break end
        start = start - 1
    end
    local chars = utf8_decode(text:sub(start, stop))
    local char = chars[#chars] or chars[1]
    return char and char.cp or 0xFFFD, char and char.start + start - 1 or start
end

local function next_codepoint(text, position)
    if position > #text then return nil end
    local chars = utf8_decode(text:sub(position, position + 3))
    local char = chars[1]
    if not char then return 0xFFFD, position end
    return char.cp, position + #char.text - 1
end

local function is_added_word_char(cp)
    return cp == 95 or is_letter(cp) or is_number(cp)
end

local function literal_boundaries_ok(text, start_pos, stop_pos)
    local before = previous_codepoint(text, start_pos)
    if before and is_added_word_char(before) then return false end
    local after = next_codepoint(text, stop_pos + 1)
    if after and is_added_word_char(after) then return false end
    return true
end

local function strip_left_whitespace(text, start_pos, floor)
    local cursor = start_pos
    while cursor > floor do
        local cp, previous_start = previous_codepoint(text, cursor)
        if not cp or not is_whitespace(cp) then break end
        cursor = previous_start
    end
    return cursor
end

local function strip_right_whitespace(text, stop_pos)
    local cursor = stop_pos + 1
    while cursor <= #text do
        local cp, char_stop = next_codepoint(text, cursor)
        if not cp or not is_whitespace(cp) then break end
        cursor = char_stop + 1
    end
    return cursor - 1
end

local function map_normalized_span(view, start_pos, stop_pos)
    if view.identity then return start_pos, stop_pos end
    local raw_start, raw_stop = view.starts[start_pos], view.stops[stop_pos]
    if raw_start == nil or raw_stop == nil or raw_stop <= raw_start then return nil end
    return raw_start, raw_stop
end

local function split_added_tokens(text, entries, normalizer)
    if #entries == 0 or text == "" then return text == "" and {} or { { text = text } } end
    local needs_view = false
    for _, entry in ipairs(entries) do
        if entry.match_norm ~= nil then needs_view = true; break end
    end
    local view
    if needs_view then
        assert(normalizer ~= nil, "normalized added tokens require a tokenizer normalizer")
        view = normalizer.view(text)
        if view.text == "" then view = nil end
    end
    local states = {}
    for index = 1, #entries do states[index] = { position = 1, candidate = nil } end
    local function find_candidate(index, entry, cursor)
        local state = states[index]
        if state.candidate and state.candidate.start < cursor then state.candidate = nil end
        while not state.candidate do
            local literal = entry.match_raw
            local normalized = false
            if literal == nil and view ~= nil then
                literal = entry.match_norm
                normalized = true
            end
            if literal == nil then return nil end
            if normalized then
                local search = state.position
                local found = false
                while search <= #view.text do
                    local start_pos, stop_pos = view.text:find(literal, search, true)
                    if not start_pos then break end
                    local raw_start, raw_stop = map_normalized_span(view, start_pos, stop_pos)
                    if raw_start ~= nil then
                        if raw_start < cursor then
                            search = start_pos + 1
                        elseif not entry.single_word or literal_boundaries_ok(text, raw_start, raw_stop) then
                            state.candidate = { entry = entry, start = raw_start, stop = raw_stop }
                            state.position = start_pos + 1
                            found = true
                            break
                        else
                            search = start_pos + 1
                        end
                    else
                        search = start_pos + 1
                    end
                end
                if not found and state.candidate == nil then
                    state.position = math.max(state.position, #view.text + 1)
                    return nil
                end
            else
                local search = math.max(state.position, cursor)
                local found = false
                while search <= #text do
                    local start_pos, stop_pos = text:find(literal, search, true)
                    if not start_pos then break end
                    if not entry.single_word or literal_boundaries_ok(text, start_pos, stop_pos) then
                        state.candidate = { entry = entry, start = start_pos, stop = stop_pos }
                        state.position = start_pos + 1
                        found = true
                        break
                    end
                    search = start_pos + 1
                end
                if not found and state.candidate == nil then
                    state.position = math.max(state.position, #text + 1)
                    return nil
                end
            end
        end
        return state.candidate
    end
    local result, cursor = {}, 1
    while cursor <= #text do
        local best, best_index
        for index, entry in ipairs(entries) do
            local candidate = find_candidate(index, entry, cursor)
            if candidate then
                if best == nil or candidate.start < best.start
                    or (candidate.start == best.start
                        and ((candidate.stop - candidate.start) > (best.stop - best.start)
                            or ((candidate.stop - candidate.start) == (best.stop - best.start)
                                and #candidate.entry.content > #best.entry.content))) then
                    best, best_index = candidate, index
                end
            end
        end
        if best == nil then break end
        local entry = best.entry
        local start_pos, stop_pos = best.start, best.stop
        if entry.lstrip then start_pos = strip_left_whitespace(text, start_pos, cursor) end
        if entry.rstrip then stop_pos = strip_right_whitespace(text, stop_pos) end
        if start_pos > cursor then result[#result + 1] = { text = text:sub(cursor, start_pos - 1) } end
        result[#result + 1] = { literal = entry.content }
        states[best_index].candidate = nil
        cursor = stop_pos + 1
    end
    if cursor <= #text then result[#result + 1] = { text = text:sub(cursor) } end
    return result
end

local function parse_added_tokens(value, name)
    if value == nil then return {} end
    assert(type(value) == "table", name .. " added_tokens must be an array")
    local length, count = #value, 0
    for key in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key <= length and key % 1 == 0,
            name .. " added_tokens must be a dense array")
        count = count + 1
    end
    assert(count == length, name .. " added_tokens must be a dense array")
    local result, seen = {}, {}
    local allowed = {
        content = true, special = true, normalized = true, lstrip = true, rstrip = true, single_word = true,
    }
    for index = 1, length do
        local spec = value[index]
        if type(spec) == "string" then spec = { content = spec } end
        assert(type(spec) == "table", name .. " added token entries must be strings or tables")
        for key in pairs(spec) do
            assert(allowed[key], "unknown " .. name .. " added token option: " .. tostring(key))
        end
        local content = spec.content
        assert(type(content) == "string" and content ~= "",
            name .. " added token content must be a non-empty string")
        assert(not seen[content], name .. " added_tokens contains duplicate token: " .. content)
        seen[content] = true
        local special = default(spec.special, false)
        assert(type(special) == "boolean", name .. " added token special must be a boolean")
        local normalized = default(spec.normalized, not special)
        assert(type(normalized) == "boolean", name .. " added token normalized must be a boolean")
        local lstrip = default(spec.lstrip, false)
        assert(type(lstrip) == "boolean", name .. " added token lstrip must be a boolean")
        local rstrip = default(spec.rstrip, false)
        assert(type(rstrip) == "boolean", name .. " added token rstrip must be a boolean")
        local single_word = default(spec.single_word, false)
        assert(type(single_word) == "boolean", name .. " added token single_word must be a boolean")
        result[index] = {
            content = content, special = special, normalized = normalized,
            lstrip = lstrip, rstrip = rstrip, single_word = single_word,
        }
    end
    return result
end

local function copy_added_tokens(entries)
    local result = {}
    for index, entry in ipairs(entries) do
        result[index] = {
            content = entry.content, special = entry.special, normalized = entry.normalized,
            lstrip = entry.lstrip, rstrip = entry.rstrip, single_word = entry.single_word,
        }
    end
    return result
end

local function build_literal_entries(added_entries, special_set, extra_entries)
    local entries, by_content = {}, {}
    local function add(entry, skip_existing)
        if by_content[entry.content] then
            assert(skip_existing, "conflicting literal token configuration: " .. entry.content)
            return
        end
        by_content[entry.content] = entry
        entries[#entries + 1] = entry
    end
    for _, entry in ipairs(added_entries or {}) do add(entry, false) end
    for token in pairs(special_set) do
        if not by_content[token] then
            add({
                content = token, special = true, normalized = false,
                lstrip = false, rstrip = false, single_word = false,
            }, true)
        end
    end
    for _, entry in ipairs(extra_entries or {}) do add(entry, true) end
    table.sort(entries, function(left, right)
        if #left.content ~= #right.content then return #left.content > #right.content end
        return left.content < right.content
    end)
    return entries
end

local function prepare_literal_entries(entries, normalizer)
    for _, entry in ipairs(entries) do
        entry.match_raw, entry.match_norm = nil, nil
        if entry.normalized then
            if normalizer then
                local literal = normalizer.literal(entry.content)
                if literal ~= "" then entry.match_norm = literal end
            else
                entry.match_raw = entry.content
            end
        else
            entry.match_raw = entry.content
        end
    end
end

local function build_vocab(input, special_tokens, added_tokens, name)
    assert(type(input) == "table", name .. " vocab must be a table")
    local tokens, map, numeric, count = {}, {}, 0, 0
    for key in pairs(input) do
        count = count + 1
        if type(key) == "number" and key >= 1 and key % 1 == 0 then numeric = numeric + 1 end
    end
    assert(count > 0, name .. " vocab must contain at least one token")
    if numeric == count then
        local length = #input
        assert(numeric == length, name .. " vocab must be a dense array")
        for index = 1, length do
            local token = input[index]
            assert(type(token) == "string" and token ~= "", name .. " vocab tokens must be non-empty strings")
            assert(not map[token], name .. " vocab contains duplicate token: " .. token)
            tokens[index], map[token] = token, index
        end
    else
        local entries, max_id = {}, 0
        for token, id in pairs(input) do
            assert(type(token) == "string" and token ~= "", name .. " vocab keys must be non-empty token strings")
            assert(type(id) == "number" and id >= 1 and id < 2^53 and id % 1 == 0,
                name .. " vocab IDs must be positive one-based integers")
            entries[#entries + 1] = { id, token }
            max_id = math.max(max_id, id)
        end
        assert(max_id == #entries, name .. " vocab IDs must be dense starting at 1")
        table.sort(entries, function(left, right) return left[1] < right[1] end)
        for index, entry in ipairs(entries) do tokens[index] = entry[2] end
        for index, token in ipairs(tokens) do map[token] = index end
    end
    if special_tokens ~= nil then
        assert(type(special_tokens) == "table", name .. " special_tokens must be a table")
        for index = 1, #special_tokens do
            local token = special_tokens[index]
            assert(type(token) == "string" and token ~= "", name .. " special tokens must be non-empty strings")
            if not map[token] then
                tokens[#tokens + 1] = token
                map[token] = #tokens
            end
        end
    end
    for _, entry in ipairs(added_tokens or {}) do
        if not map[entry.content] then
            tokens[#tokens + 1] = entry.content
            map[entry.content] = #tokens
        end
    end
    return tokens, map
end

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

local function parse_config_object(value, label, allow_behavior)
    assert(getmetatable(value) == json.object, label .. " must contain a JSON object")
    for key in pairs(value) do
        local known = named_role_set[key] or config_metadata_keys[key] or key == "additional_special_tokens"
            or key == "extra_special_tokens" or (allow_behavior and (config_behavior_keys[key]
                or key == "added_tokens_decoder"))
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
    assert(type(ids) == "table", "convert_ids_to_tokens expects an ID array")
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

local batch_encode_options = {
    add_special_tokens = true, max_length = true, truncation = true,
    padding = true, padding_side = true, truncation_side = true,
    pad_token_id = true, pad_to_multiple_of = true,
    return_attention_mask = true, return_token_type_ids = true,
    return_tensors = true, device = true,
}
local batch_trigger_options = {
    padding = true, padding_side = true, truncation_side = true,
    pad_token_id = true, pad_to_multiple_of = true,
    return_attention_mask = true, return_token_type_ids = true,
    return_tensors = true, device = true,
}

local function batch_positive_integer(value, message)
    assert(type(value) == "number" and value == value and value >= 1 and value < 2^53 and value % 1 == 0, message)
end

local function batch_texts(texts, kind)
    assert(type(texts) == "table", kind .. " encode_batch expects a text array")
    local count = 0
    for key in pairs(texts) do
        assert(type(key) == "number" and key >= 1 and key <= #texts and key % 1 == 0,
            kind .. " encode_batch texts must be a dense array of strings")
        count = count + 1
    end
    assert(count == #texts, kind .. " encode_batch texts must be a dense array of strings")
    assert(#texts > 0, kind .. " encode_batch expects at least one text")
    for index = 1, #texts do
        assert(type(texts[index]) == "string", kind .. " encode_batch texts must be strings")
    end
    return #texts
end

local function batch_special_parts(self, add_special)
    if self._kind == "WordPiece" then
        if not add_special then return {}, {} end
        assert(self._cls_id ~= nil, "WordPiece cls_token is not in vocabulary")
        assert(self._sep_id ~= nil, "WordPiece sep_token is not in vocabulary")
        return { self._cls_id }, { self._sep_id }
    end
    local prefix, suffix = {}, {}
    if add_special and self._add_bos_token and self._bos_id then prefix[1] = self._bos_id end
    if add_special and self._add_eos_token and self._eos_id then suffix[1] = self._eos_id end
    return prefix, suffix
end

local function encode_batch_structured(self, texts, options, kind)
    options = check_options(options, batch_encode_options, kind .. " encode_batch")
    local count = batch_texts(texts, kind)
    local add_special = default(options.add_special_tokens, true)
    assert(type(add_special) == "boolean", kind .. " encode_batch add_special_tokens must be a boolean")

    local raw_padding = options.padding
    local padding_mode
    if raw_padding == nil or raw_padding == false or raw_padding == "do_not_pad" then
        padding_mode = "none"
    elseif raw_padding == true or raw_padding == "longest" then
        padding_mode = "longest"
    elseif raw_padding == "max_length" then
        padding_mode = "max_length"
    else
        assert(false, kind .. " encode_batch padding must be false, true, 'longest', 'max_length', or 'do_not_pad'")
    end
    local padding_side = default(options.padding_side, "right")
    assert(padding_side == "left" or padding_side == "right",
        kind .. " encode_batch padding_side must be 'left' or 'right'")
    local truncation_side = default(options.truncation_side, "right")
    assert(truncation_side == "left" or truncation_side == "right",
        kind .. " encode_batch truncation_side must be 'left' or 'right'")

    local max_length = options.max_length
    if max_length ~= nil then
        batch_positive_integer(max_length, kind .. " encode_batch max_length must be a positive exact integer")
    end
    local raw_truncation = options.truncation
    local truncation_enabled
    if raw_truncation == nil then
        truncation_enabled = max_length ~= nil
    elseif raw_truncation == false or raw_truncation == "do_not_truncate" then
        truncation_enabled = false
    elseif raw_truncation == true or raw_truncation == "longest_first" then
        truncation_enabled = true
    else
        assert(false, kind .. " encode_batch truncation must be a boolean, 'longest_first', or 'do_not_truncate'")
    end
    if truncation_enabled then
        assert(max_length ~= nil, kind .. " encode_batch max_length is required when truncation is enabled")
    end
    if padding_mode == "max_length" then
        assert(max_length ~= nil, kind .. " encode_batch padding='max_length' requires max_length")
    end

    local multiple = options.pad_to_multiple_of
    if multiple ~= nil then
        batch_positive_integer(multiple, kind .. " encode_batch pad_to_multiple_of must be a positive exact integer")
        assert(padding_mode ~= "none", kind .. " encode_batch pad_to_multiple_of requires padding")
        if padding_mode == "max_length" then
            assert(max_length % multiple == 0,
                kind .. " encode_batch max_length must be a multiple of pad_to_multiple_of")
        elseif truncation_enabled and max_length ~= nil then
            assert(max_length % multiple == 0,
                kind .. " encode_batch max_length must be a multiple of pad_to_multiple_of when truncation and padding are active")
        end
    end

    local pad_token_id = options.pad_token_id
    if pad_token_id ~= nil then
        assert(type(pad_token_id) == "number" and pad_token_id >= 1 and pad_token_id <= self:vocab_size()
            and pad_token_id % 1 == 0,
            kind .. " encode_batch pad_token_id must be a one-based token ID in the vocabulary")
    end
    if padding_mode ~= "none" and pad_token_id == nil then pad_token_id = self._pad_id end
    if padding_mode ~= "none" then
        assert(pad_token_id ~= nil,
            kind .. " encode_batch padding requires pad_token_id or a pad_token in the vocabulary")
    end

    local return_attention_mask = default(options.return_attention_mask, true)
    local return_token_type_ids = default(options.return_token_type_ids, true)
    assert(type(return_attention_mask) == "boolean",
        kind .. " encode_batch return_attention_mask must be a boolean")
    assert(type(return_token_type_ids) == "boolean",
        kind .. " encode_batch return_token_type_ids must be a boolean")
    local return_tensors = options.return_tensors
    if return_tensors == nil or return_tensors == false then
        return_tensors = "lua"
    end
    assert(return_tensors == "lua" or return_tensors == "tensor",
        kind .. " encode_batch return_tensors must be 'lua' or 'tensor'")
    local requested_device = options.device
    local tensor_device
    if requested_device ~= nil then
        assert(return_tensors == "tensor",
            kind .. " encode_batch device requires return_tensors='tensor'")
        assert(type(requested_device) == "string" and requested_device ~= "",
            kind .. " encode_batch device must be a non-empty string")
        tensor_device = devices.normalize(requested_device)
    elseif return_tensors == "tensor" then
        tensor_device = "cpu"
    end

    local prefix, suffix = batch_special_parts(self, add_special)
    local prefix_count, suffix_count = #prefix, #suffix
    local content_limit
    if truncation_enabled then
        content_limit = max_length - prefix_count - suffix_count
        assert(content_limit >= 0, kind .. " encode_batch max_length is smaller than the added special tokens")
    end

    local rows = {}
    for index = 1, count do
        local full_ids = self:encode(texts[index], { add_special_tokens = add_special })
        local content = {}
        for cursor = prefix_count + 1, #full_ids - suffix_count do
            content[#content + 1] = full_ids[cursor]
        end
        if content_limit ~= nil and #content > content_limit then
            local kept = {}
            if truncation_side == "right" then
                for cursor = 1, content_limit do kept[cursor] = content[cursor] end
            else
                local start = #content - content_limit + 1
                for cursor = 1, content_limit do kept[cursor] = content[start + cursor - 1] end
            end
            content = kept
        end
        local row = {}
        for _, id in ipairs(prefix) do row[#row + 1] = id end
        for _, id in ipairs(content) do row[#row + 1] = id end
        for _, id in ipairs(suffix) do row[#row + 1] = id end
        if padding_mode == "max_length" and #row > max_length then
            assert(false, kind .. " encode_batch sequence length " .. #row
                .. " exceeds max_length " .. max_length .. " without truncation")
        end
        rows[index] = row
    end

    local longest = 0
    for index = 1, count do
        if #rows[index] > longest then longest = #rows[index] end
    end
    local target
    if padding_mode == "longest" then
        target = longest
    elseif padding_mode == "max_length" then
        target = max_length
    end
    if target ~= nil and multiple ~= nil and target > 0 and target % multiple ~= 0 then
        target = target + (multiple - target % multiple)
    end

    local ids_rows, mask_rows, type_rows = {}, {}, {}
    for index = 1, count do
        local row = rows[index]
        local pad_count = target ~= nil and target - #row or 0
        assert(pad_count >= 0, kind .. " encode_batch sequence length exceeds padding target")
        local ids, mask, types = {}, {}, {}
        local function append_padding()
            for _ = 1, pad_count do
                ids[#ids + 1] = pad_token_id
                mask[#mask + 1] = 0
                types[#types + 1] = 0
            end
        end
        if padding_mode ~= "none" and padding_side == "left" then append_padding() end
        for cursor = 1, #row do
            ids[#ids + 1] = row[cursor]
            mask[#mask + 1] = 1
            types[#types + 1] = 0
        end
        if padding_mode ~= "none" and padding_side == "right" then append_padding() end
        ids_rows[index], mask_rows[index], type_rows[index] = ids, mask, types
    end

    local result = { input_ids = ids_rows }
    if return_attention_mask then result.attention_mask = mask_rows end
    if return_token_type_ids then result.token_type_ids = type_rows end
    if return_tensors == "tensor" then
        local width = #ids_rows[1]
        for index = 2, count do
            assert(#ids_rows[index] == width,
                kind .. " encode_batch cannot return tensors for variable-length sequences; enable padding")
        end
        local function make_tensor(field_rows)
            local flat, cursor = {}, 0
            for row_index = 1, #field_rows do
                local row = field_rows[row_index]
                for column = 1, #row do
                    cursor = cursor + 1
                    flat[cursor] = row[column]
                end
            end
            return tensor.new(flat, { #field_rows, width }, { dtype = "int64", device = tensor_device })
        end
        result.input_ids = make_tensor(ids_rows)
        if return_attention_mask then result.attention_mask = make_tensor(mask_rows) end
        if return_token_type_ids then result.token_type_ids = make_tensor(type_rows) end
    end
    return result
end

local function encode_batch_dispatch(self, texts, options, kind)
    local batch_mode = false
    if options ~= nil then
        assert(type(options) == "table", kind .. " encode_batch options must be a table")
        for name in pairs(batch_trigger_options) do
            if options[name] ~= nil then
                batch_mode = true
                break
            end
        end
    end
    if batch_mode then return encode_batch_structured(self, texts, options, kind) end
    assert(type(texts) == "table", kind .. " encode_batch expects a text array")
    local result = {}
    for index = 1, #texts do result[index] = self:encode(texts[index], options) end
    return result
end

function methods_bpe:encode_batch(texts, options)
    return encode_batch_dispatch(self, texts, options, "BPE")
end

function methods_bpe:decode(ids, options)
    assert(type(ids) == "table", "BPE decode expects an ID array")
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
    assert(type(id_lists) == "table", "BPE decode_batch expects an ID array array")
    local result = {}
    for index = 1, #id_lists do result[index] = self:decode(id_lists[index], options) end
    return result
end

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

function tokenizer.BPE(options) return new_bpe(options) end

function tokenizer.train_bpe(texts, options)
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
    assert(type(ids) == "table", "convert_ids_to_tokens expects an ID array")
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
    assert(type(ids) == "table", "WordPiece decode expects an ID array")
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
    assert(type(id_lists) == "table", "WordPiece decode_batch expects an ID array array")
    local result = {}
    for index = 1, #id_lists do result[index] = self:decode(id_lists[index], options) end
    return result
end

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

function tokenizer.WordPiece(options) return new_wordpiece(options) end

function tokenizer.load_bpe(vocab_path, merges_path, options)
    options = load_bpe_options(options)
    local vocab = load_bpe_vocab_file(vocab_path)
    local merges = load_bpe_merges_file(merges_path)
    local resolved = {}
    for key, value in pairs(options) do resolved[key] = value end
    resolved.vocab, resolved.merges = vocab, merges
    return new_bpe(resolved)
end

function tokenizer.load_wordpiece(vocab_path, options)
    options = check_options(options, {
        do_lower_case = true, strip_accents = true, tokenize_chinese_chars = true,
        never_split = true, max_input_chars_per_word = true, unk_token = true, sep_token = true,
        pad_token = true, cls_token = true, mask_token = true, bos_token = true, eos_token = true,
        special_tokens = true, added_tokens = true,
    }, "load_wordpiece")
    local vocab = load_wordpiece_vocab_file(vocab_path)
    local resolved = {}
    for key, value in pairs(options) do resolved[key] = value end
    resolved.vocab = vocab
    return new_wordpiece(resolved)
end

function tokenizer.from_pretrained(directory, options)
    assert(type(directory) == "string" and directory ~= "" and not directory:find("\0", 1, true),
        "tokenizer directory must be a non-empty string")
    options = check_options(options, { kind = true }, "from_pretrained")
    local kind = options.kind
    assert(kind == nil or kind == "bpe" or kind == "wordpiece",
        "from_pretrained kind must be 'bpe' or 'wordpiece'")
    local vocab_json_path = join_path(directory, "vocab.json")
    local merges_path = join_path(directory, "merges.txt")
    local vocab_txt_path = join_path(directory, "vocab.txt")
    if kind == "bpe" then
        assert(file_exists(vocab_json_path), "missing tokenizer vocab.json in " .. directory)
        assert(file_exists(merges_path), "missing tokenizer merges.txt in " .. directory)
    elseif kind == "wordpiece" then
        assert(file_exists(vocab_txt_path), "missing tokenizer vocab.txt in " .. directory)
    else
        local has_bpe = file_exists(vocab_json_path) and file_exists(merges_path)
        local has_wordpiece = file_exists(vocab_txt_path)
        if has_bpe and has_wordpiece then
            error("ambiguous tokenizer directory " .. directory .. "; pass kind='bpe' or kind='wordpiece'", 2)
        elseif has_bpe then
            kind = "bpe"
        elseif has_wordpiece then
            kind = "wordpiece"
        else
            assert(not file_exists(join_path(directory, "tokenizer.json")),
                "tokenizer.json files are not supported; provide vocab.json/merges.txt or vocab.txt")
            assert(not file_exists(join_path(directory, "tokenizer.model"))
                and not file_exists(join_path(directory, "spiece.model")),
                "SentencePiece tokenizer models are not supported")
            error("tokenizer directory " .. directory .. " must contain vocab.json and merges.txt or vocab.txt", 2)
        end
    end
    local base_tokens, base_map
    if kind == "bpe" then
        base_tokens, base_map = load_bpe_vocab_file(vocab_json_path)
    else
        base_tokens = load_wordpiece_vocab_file(vocab_txt_path)
        base_map = {}
        for index, token in ipairs(base_tokens) do base_map[token] = index end
    end

    local config_path = join_path(directory, "tokenizer_config.json")
    local config_object = read_optional_json(config_path, "tokenizer_config.json")
    local config_fields = config_object and parse_config_object(config_object, "tokenizer_config.json", true)
        or empty_config_fields()
    local special_map_object = read_optional_json(join_path(directory, "special_tokens_map.json"),
        "special_tokens_map.json")
    local map_fields = special_map_object and parse_config_object(special_map_object, "special_tokens_map.json", false)
        or empty_config_fields()
    local added_object = read_optional_json(join_path(directory, "added_tokens.json"), "added_tokens.json")
    local legacy_added = added_object and parse_added_tokens_json(added_object, "added_tokens.json") or {}
    local merged = merge_config_fields(config_fields, map_fields)
    validate_behavior(config_fields.behavior, kind)

    local special_specs, special_order = {}, {}
    local special_contents = {}
    local named_options = {}
    local primary_roles = kind == "bpe" and { "unk_token", "bos_token", "eos_token" }
        or { "unk_token", "sep_token", "pad_token", "cls_token", "mask_token", "bos_token", "eos_token" }
    local primary_set = {}
    for _, role in ipairs(primary_roles) do primary_set[role] = true end
    local defaults = kind == "bpe" and {
        unk_token = "<|endoftext|>", bos_token = "<|endoftext|>", eos_token = "<|endoftext|>",
    } or {
        unk_token = "[UNK]", sep_token = "[SEP]", pad_token = "[PAD]",
        cls_token = "[CLS]", mask_token = "[MASK]",
    }
    for _, token in pairs(defaults) do special_contents[token] = true end
    for _, role in ipairs(named_role_order[kind]) do
        local value = merged.named[role]
        if value == false then
            if primary_set[role] then named_options[role] = false end
        elseif value ~= nil then
            local spec = copy_spec(value)
            spec.special = true
            add_special_spec(special_order, special_specs, spec, "special token role " .. role)
            special_contents[spec.content] = true
            if primary_set[role] then named_options[role] = spec.content end
        end
    end
    for _, item in ipairs(merged.additional) do
        local spec = copy_spec(item)
        spec.special = true
        add_special_spec(special_order, special_specs, spec, "special token")
        special_contents[spec.content] = true
    end

    local declared_by_content = {}
    for _, entry in ipairs(config_fields.added_decoder) do
        local spec = copy_spec(entry.spec)
        if special_contents[spec.content] then spec.special = true end
        local existing = declared_by_content[spec.content]
        assert(existing == nil, "duplicate added token definition: " .. spec.content)
        declared_by_content[spec.content] = { id = entry.id, spec = spec }
    end
    for content, id in pairs(legacy_added) do
        local existing = declared_by_content[content]
        if existing then
            assert(existing.id == id, "conflicting added token ID for " .. content)
        else
            local special = special_contents[content] == true
            declared_by_content[content] = {
                id = id,
                spec = {
                    content = content, special = special, normalized = not special,
                    lstrip = false, rstrip = false, single_word = false,
                },
            }
        end
    end

    local declared = {}
    for _, entry in pairs(declared_by_content) do declared[#declared + 1] = entry end
    table.sort(declared, function(left, right)
        if left.id ~= right.id then return left.id < right.id end
        return left.spec.content < right.spec.content
    end)
    local seen_ids, extras = {}, {}
    for _, entry in ipairs(declared) do
        assert(not seen_ids[entry.id], "duplicate added token ID: " .. tostring(entry.id))
        seen_ids[entry.id] = true
        local base_id = base_map[entry.spec.content]
        if base_id then
            assert(entry.id == base_id - 1, ("added token %s has file ID %d, expected %d")
                :format(entry.spec.content, entry.id, base_id - 1))
        else
            assert(entry.id >= #base_tokens, ("added token %s has file ID %d below base vocabulary size %d")
                :format(entry.spec.content, entry.id, #base_tokens))
            extras[#extras + 1] = entry
        end
    end
    local final_tokens, final_map = {}, {}
    for index, token in ipairs(base_tokens) do final_tokens[index], final_map[token] = token, index end
    for index, entry in ipairs(extras) do
        local expected = #base_tokens + index - 1
        assert(entry.id == expected, ("added token %s has file ID %d, expected %d")
            :format(entry.spec.content, entry.id, expected))
        assert(final_map[entry.spec.content] == nil, "duplicate token: " .. entry.spec.content)
        final_tokens[#final_tokens + 1] = entry.spec.content
        final_map[entry.spec.content] = #final_tokens
    end

    local metadata, metadata_by_content = {}, {}
    for _, entry in ipairs(declared) do
        local spec = entry.spec
        if special_contents[spec.content] then spec.special = true end
        metadata[#metadata + 1], metadata_by_content[spec.content] = spec, spec
    end
    for _, item in ipairs(special_order) do
        local existing = metadata_by_content[item.content]
        if existing then
            existing.special = true
        else
            local spec = copy_spec(item)
            spec.special = true
            if final_map[spec.content] == nil then
                final_tokens[#final_tokens + 1] = spec.content
                final_map[spec.content] = #final_tokens
            end
            metadata[#metadata + 1], metadata_by_content[spec.content] = spec, spec
        end
    end
    local special_tokens = {}
    for index, item in ipairs(special_order) do special_tokens[index] = item.content end

    local resolved = { vocab = final_tokens, special_tokens = special_tokens, added_tokens = metadata }
    for role, value in pairs(named_options) do resolved[role] = value end
    local behavior = config_fields.behavior
    if kind == "bpe" then
        for _, key in ipairs({ "byte_level", "lowercase", "add_prefix_space", "add_bos_token", "add_eos_token" }) do
            if behavior[key] ~= nil then resolved[key] = behavior[key] end
        end
        local merges = load_bpe_merges_file(merges_path)
        resolved.merges = merges
        return new_bpe(resolved)
    end
    for _, key in ipairs({ "do_lower_case", "strip_accents", "tokenize_chinese_chars",
        "max_input_chars_per_word" }) do
        if behavior[key] ~= nil then resolved[key] = behavior[key] end
    end
    if behavior.never_split then
        local never_split = {}
        for index, token in ipairs(behavior.never_split) do never_split[index] = token end
        resolved.never_split = never_split
    end
    return new_wordpiece(resolved)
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

function tokenizer.train_wordpiece(texts, options)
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

local sentencepiece = require("snowmoon.data.sentencepiece")

function tokenizer.load_sentencepiece(path, options)
    return sentencepiece.load(path, options)
end

function tokenizer.SentencePiece(state)
    return sentencepiece.from_state(state)
end

return tokenizer
