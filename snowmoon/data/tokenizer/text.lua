-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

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

build_byte_tables()

return {
    accent_map = accent_map,
    byte_to_char = byte_to_char,
    cp_to_byte = cp_to_byte,
    add_accents = add_accents,
    build_byte_tables = build_byte_tables,
    byte_level_symbols = byte_level_symbols,
    char_class = char_class,
    in_ranges = in_ranges,
    is_chinese_char = is_chinese_char,
    is_combining_mark = is_combining_mark,
    is_control = is_control,
    is_letter = is_letter,
    is_number = is_number,
    is_punctuation = is_punctuation,
    is_whitespace = is_whitespace,
    letter_ranges = letter_ranges,
    lower_cp = lower_cp,
    normalize_bytes = normalize_bytes,
    number_ranges = number_ranges,
    pretokenize_chunks = pretokenize_chunks,
    punctuation_ranges = punctuation_ranges,
    strip_accents = strip_accents,
    utf8_char_symbols = utf8_char_symbols,
    utf8_decode = utf8_decode,
    utf8_encode = utf8_encode,
    utf8_lower = utf8_lower,
    utf8_transform = utf8_transform,
}
