-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local tensor = require("snowmoon.core.tensor")

local batch_encoding = require("snowmoon.data.batch_encoding")
local text = require("snowmoon.data.tokenizer.text")

local accent_map = text.accent_map
local is_chinese_char = text.is_chinese_char
local is_combining_mark = text.is_combining_mark
local is_control = text.is_control
local is_letter = text.is_letter
local is_number = text.is_number
local is_whitespace = text.is_whitespace
local lower_cp = text.lower_cp
local utf8_decode = text.utf8_decode
local utf8_encode = text.utf8_encode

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

local function normalize_id_input(value, label)
    if type(value) == "table" then
        local state = tensor.state(value)
        if state then
            assert(#state.shape == 1, label .. " expects a 1D ID tensor")
            assert(state.buffer.dtype == "int32" or state.buffer.dtype == "int64",
                label .. " ID tensor must use int32 or int64")
            local ids = {}
            for index = 1, state.shape[1] do ids[index] = tonumber(value:get(index)) end
            return ids
        end
        return value
    end
    error(label .. " expects an ID array", 0)
end

local function normalize_id_batch(value, label)
    if type(value) == "table" then
        local state = tensor.state(value)
        if state then
            assert(#state.shape == 2, label .. " expects a 2D ID tensor")
            assert(state.buffer.dtype == "int32" or state.buffer.dtype == "int64",
                label .. " ID tensor must use int32 or int64")
            local rows = {}
            for row = 1, state.shape[1] do
                local ids = {}
                for column = 1, state.shape[2] do ids[column] = tonumber(value:get(row, column)) end
                rows[row] = ids
            end
            return rows
        end
        return value
    end
    error(label .. " expects an ID array array", 0)
end

local function encode_batch_dispatch(self, texts, options, kind)
    return batch_encoding.encode_batch(self, texts, options, kind)
end

return {
    build_literal_entries = build_literal_entries,
    build_vocab = build_vocab,
    build_wordpiece_view = build_wordpiece_view,
    check_options = check_options,
    copy_added_tokens = copy_added_tokens,
    copy_pairs = copy_pairs,
    copy_strings = copy_strings,
    default = default,
    encode_batch_dispatch = encode_batch_dispatch,
    normalize_id_input = normalize_id_input,
    normalize_id_batch = normalize_id_batch,
    is_added_word_char = is_added_word_char,
    literal_boundaries_ok = literal_boundaries_ok,
    map_normalized_span = map_normalized_span,
    next_codepoint = next_codepoint,
    normalize_wordpiece_literal = normalize_wordpiece_literal,
    optional = optional,
    parse_added_tokens = parse_added_tokens,
    prepare_literal_entries = prepare_literal_entries,
    previous_codepoint = previous_codepoint,
    split_added_tokens = split_added_tokens,
    strip_left_whitespace = strip_left_whitespace,
    strip_right_whitespace = strip_right_whitespace,
}
