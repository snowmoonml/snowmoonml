-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Custom SentencePiece NormalizerSpec charsmap compiler.
-- Parses SentencePiece TSV rules (hex codepoint sequences, optional empty
-- target for deletion), removes duplicate sources with last-rule-wins semantics,
-- and builds the precompiled charsmap blob:
--   <uint32 little-endian trie byte size><Darts-clone double array><normalized strings>
-- The double-array builder constructs valid XOR-addressed Darts units accepted
-- by Snowmoon's parser and native SentencePiece v0.2.3 (not byte-identical to
-- Darts' own block allocator, but structurally equivalent).

local bit = require("bit")

local charsmap = {}

local function bytewise_less(left, right)
    local length = math.min(#left, #right)
    for index = 1, length do
        local l, r = left:byte(index), right:byte(index)
        if l ~= r then return l < r end
    end
    return #left < #right
end

local function utf8_encode(codepoint)
    assert(type(codepoint) == "number" and codepoint == codepoint
        and codepoint >= 0 and codepoint <= 0x10FFFF and codepoint % 1 == 0
        and not (codepoint >= 0xD800 and codepoint <= 0xDFFF),
        "invalid SentencePiece charsmap codepoint")
    if codepoint < 0x80 then
        return string.char(codepoint)
    elseif codepoint < 0x800 then
        return string.char(0xC0 + math.floor(codepoint / 0x40), 0x80 + codepoint % 0x40)
    elseif codepoint < 0x10000 then
        return string.char(0xE0 + math.floor(codepoint / 0x1000),
            0x80 + math.floor(codepoint / 0x40) % 0x40,
            0x80 + codepoint % 0x40)
    end
    return string.char(0xF0 + math.floor(codepoint / 0x40000),
        0x80 + math.floor(codepoint / 0x1000) % 0x40,
        0x80 + math.floor(codepoint / 0x40) % 0x40,
        0x80 + codepoint % 0x40)
end

local function parse_field(text, label, line_number)
    local result = {}
    local pos = 1
    while pos <= #text do
        local stop = text:find(" ", pos, true)
        local token
        if stop == nil then
            token = text:sub(pos)
            pos = #text + 1
        else
            token = text:sub(pos, stop - 1)
            pos = stop + 1
        end
        if token ~= "" then
            if token:sub(1, 2) == "U+" then token = token:sub(3) end
            assert(token ~= "" and token:match("^[0-9A-Fa-f]+$") ~= nil,
                ("SentencePiece normalization TSV line %d has invalid %s codepoint: %s")
                    :format(line_number, label, token))
            local codepoint = tonumber(token, 16)
            assert(codepoint ~= nil and codepoint <= 0x10FFFF and not (codepoint >= 0xD800 and codepoint <= 0xDFFF),
                ("SentencePiece normalization TSV line %d has invalid %s codepoint: %s")
                    :format(line_number, label, token))
            assert(codepoint ~= 0,
                ("SentencePiece normalization TSV line %d must not contain U+0000")
                    :format(line_number))
            result[#result + 1] = utf8_encode(codepoint)
        end
    end
    return table.concat(result)
end

local function split_tsv(line)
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
    return fields
end

local function load_tsv(path)
    assert(type(path) == "string" and path ~= "" and not path:find("\0", 1, true),
        "SentencePiece normalization_rule_tsv must be a non-empty path")
    local file, message = io.open(path, "rb")
    assert(file ~= nil, "could not read SentencePiece normalization TSV: " .. path
        .. (message and (" (" .. message .. ")") or ""))
    local entries = {}
    local line_number = 0
    for line in file:lines() do
        line_number = line_number + 1
        if line:sub(-1) == "\r" then line = line:sub(1, -2) end
        local fields = split_tsv(line)
        if #fields == 1 then fields[2] = "" end
        local source = parse_field(fields[1], "source", line_number)
        local target = parse_field(fields[2] or "", "target", line_number)
        assert(source ~= "", ("SentencePiece normalization TSV line %d has empty source"):format(line_number))
        assert(source ~= target,
            ("SentencePiece normalization TSV line %d has identity conversion"):format(line_number))
        entries[source] = target
    end
    file:close()
    assert(next(entries) ~= nil, "SentencePiece normalization TSV contains no rules")
    return entries
end

local function new_trie_node()
    return { children = {}, value = nil }
end

local function encode_unit(label, has_leaf, offset)
    assert(offset >= 0 and offset < 2^29, "SentencePiece charsmap Darts offset is too large")
    local unit
    if offset < 2^21 then
        unit = offset * 1024
    else
        assert(offset % 256 == 0, "SentencePiece charsmap Darts offset must be 256-aligned")
        unit = offset * 4 + 512
    end
    return unit + label + (has_leaf and 256 or 0)
end

local function unit_bytes(value)
    local bytes = {}
    local remainder = value
    for index = 1, 4 do
        local byte = remainder % 256
        bytes[index] = string.char(byte)
        remainder = (remainder - byte) / 256
    end
    return table.concat(bytes)
end

local function compile_entries(entries)
    local source_count = 0
    for _ in pairs(entries) do source_count = source_count + 1 end
    assert(source_count > 0, "SentencePiece normalization charsmap contains no rules")

    local target_list, target_seen = {}, {}
    for _, target in pairs(entries) do
        if not target_seen[target] then
            target_seen[target] = true
            target_list[#target_list + 1] = target
        end
    end
    table.sort(target_list, bytewise_less)
    local normalized_parts, target_offset = {}, {}
    local offset = 0
    for index, target in ipairs(target_list) do
        normalized_parts[index] = target .. "\0"
        target_offset[target] = offset
        offset = offset + #target + 1
    end
    local normalized = table.concat(normalized_parts)

    local root = new_trie_node()
    for source, target in pairs(entries) do
        local node = root
        for byte_index = 1, #source do
            local byte = source:byte(byte_index)
            local child = node.children[byte]
            if child == nil then
                child = new_trie_node()
                node.children[byte] = child
            end
            node = child
        end
        node.value = target_offset[target]
    end

    local slot_used = { [0] = true }
    local base_used = {}
    local transition_units = {}
    local leaf_units = {}
    local maximum_index = 0
    local maximum_base = 0

    local function find_base(node)
        local child_bytes = {}
        for byte in pairs(node.children) do child_bytes[#child_bytes + 1] = byte end
        table.sort(child_bytes)
        local base = 1
        while true do
            local valid = not base_used[base]
            if valid and node.value ~= nil and slot_used[base] then valid = false end
            if valid then
                for _, byte in ipairs(child_bytes) do
                    if slot_used[bit.bxor(base, byte)] then
                        valid = false
                        break
                    end
                end
            end
            if valid then return base end
            base = base + 1
        end
    end

    local function build_node(node)
        local base = find_base(node)
        base_used[base] = true
        if base > maximum_base then maximum_base = base end
        if node.value ~= nil then
            assert(not slot_used[base], "SentencePiece charsmap leaf slot collision")
            slot_used[base] = true
            leaf_units[base] = node.value
            if base > maximum_index then maximum_index = base end
        end
        local child_bytes = {}
        for byte in pairs(node.children) do child_bytes[#child_bytes + 1] = byte end
        table.sort(child_bytes)
        local children = {}
        for _, byte in ipairs(child_bytes) do
            local index = bit.bxor(base, byte)
            assert(not slot_used[index], "SentencePiece charsmap trie slot collision")
            slot_used[index] = true
            if index > maximum_index then maximum_index = index end
            children[#children + 1] = { byte = byte, child = node.children[byte], index = index }
        end
        for _, item in ipairs(children) do
            local child_base = build_node(item.child)
            transition_units[item.index] = {
                label = item.byte, has_leaf = item.child.value ~= nil,
                offset = bit.bxor(item.index, child_base),
            }
        end
        return base
    end

    local root_base = build_node(root)
    local needed = maximum_index + 1
    local function require_span(base)
        local span = bit.bor(base, 0xFF) + 1
        if span > needed then needed = span end
    end
    require_span(root_base)
    for index, unit in pairs(transition_units) do
        local next_base = bit.bxor(index, unit.offset)
        require_span(next_base)
    end
    local unit_count = math.max(256, math.ceil(needed / 256) * 256)
    local units = {}
    for index = 0, unit_count - 1 do units[index] = 0 end
    units[0] = encode_unit(0, false, root_base)
    for index, unit in pairs(transition_units) do
        units[index] = encode_unit(unit.label, unit.has_leaf, unit.offset)
    end
    for index, value in pairs(leaf_units) do
        units[index] = 2147483648 + value
    end
    local trie_parts = {}
    for index = 0, unit_count - 1 do trie_parts[index + 1] = unit_bytes(units[index]) end
    local trie_blob = table.concat(trie_parts)
    return unit_bytes(#trie_blob) .. trie_blob .. normalized
end

function charsmap.load_tsv(path)
    return load_tsv(path)
end

function charsmap.compile_entries(entries)
    return compile_entries(entries)
end

function charsmap.compile_tsv(path)
    return compile_entries(load_tsv(path))
end

return charsmap
