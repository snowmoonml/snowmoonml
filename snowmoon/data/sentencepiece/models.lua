-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local format = require("snowmoon.data.sentencepiece.format")

local K_SPACE_SYMBOL = format.K_SPACE_SYMBOL
local K_UNK_PENALTY = format.K_UNK_PENALTY
local decode_utf8_at = format.decode_utf8_at
local normalize_text = format.normalize_text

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

local function prefix_match_user(self, text, pos)
    local node = self._user_trie
    local best = 0
    local cursor = pos
    while cursor <= #text do
        local child = node.children[text:byte(cursor)]
        if child == nil then break end
        node = child
        if node.id ~= nil then best = cursor - pos + 1 end
        cursor = cursor + 1
    end
    if best > 0 then return best, true end
    local _, char_length, valid = decode_utf8_at(text, pos)
    if not valid or char_length == 0 then char_length = 1 end
    if pos + char_length - 1 > #text then char_length = #text - pos + 1 end
    return char_length, false
end

local function lookup_nonreserved(self, piece)
    local id = self._token_to_id[piece]
    if id ~= nil then
        local kind = self._types[id]
        if kind == "normal" or kind == "user_defined" then return id end
    end
    return self._unknown_id
end

local function split_words(text)
    local result = {}
    local pos, in_ws = 1, false
    while pos <= #text do
        local char, length, valid = decode_utf8_at(text, pos)
        if not valid or length == 0 then
            char, length = text:sub(pos, pos), 1
        end
        local is_ws = char == K_SPACE_SYMBOL
        if pos == 1 or is_ws then
            result[#result + 1] = ""
            in_ws = true
        end
        if in_ws and not is_ws then in_ws = false end
        result[#result] = result[#result] .. char
        pos = pos + length
    end
    return result
end

local function run_word(self, normalized)
    if normalized == "" then return {} end
    local result = {}
    for _, word in ipairs(split_words(normalized)) do
        result[#result + 1] = { piece = word, id = lookup_nonreserved(self, word) }
    end
    return result
end

local function run_char(self, normalized)
    if normalized == "" then return {} end
    local result, pos = {}, 1
    while pos <= #normalized do
        local length = prefix_match_user(self, normalized, pos)
        local piece = normalized:sub(pos, pos + length - 1)
        result[#result + 1] = { piece = piece, id = lookup_nonreserved(self, piece) }
        pos = pos + length
    end
    return result
end

local function bpe_pair_priority(left, right)
    if left.score ~= right.score then return left.score > right.score end
    return left.left < right.left
end

local function bpe_heap_push(heap, value)
    heap[#heap + 1] = value
    local index = #heap
    while index > 1 do
        local parent = math.floor(index / 2)
        if not bpe_pair_priority(heap[index], heap[parent]) then break end
        heap[index], heap[parent] = heap[parent], heap[index]
        index = parent
    end
end

local function bpe_heap_pop(heap)
    local top = heap[1]
    local last = table.remove(heap)
    if #heap > 0 then
        heap[1] = last
        local index = 1
        while true do
            local left, right = index * 2, index * 2 + 1
            local best = index
            if left <= #heap and bpe_pair_priority(heap[left], heap[best]) then best = left end
            if right <= #heap and bpe_pair_priority(heap[right], heap[best]) then best = right end
            if best == index then break end
            heap[index], heap[best] = heap[best], heap[index]
            index = best
        end
    end
    return top
end

local function bpe_lookup(self, piece)
    local id = self._token_to_id[piece]
    if id == nil then return nil end
    local kind = self._types[id]
    if kind == "normal" or kind == "user_defined" or kind == "unused" then return id end
    return nil
end

local function run_bpe(self, normalized, dropout)
    if normalized == "" then return {} end
    local symbols = {}
    local pos, index = 1, 0
    while pos <= #normalized do
        local length, frozen = prefix_match_user(self, normalized, pos)
        local piece = normalized:sub(pos, pos + length - 1)
        index = index + 1
        symbols[index] = { piece = piece, freeze = frozen, prev = index - 1, next = -1 }
        if index > 1 then symbols[index - 1].next = index end
        pos = pos + length
    end
    if #symbols == 0 then return {} end
    local heap, reverse_merge = {}, {}
    local function add_pair(left, right)
        if left < 1 or right < 1 or left > #symbols or right > #symbols then return end
        local left_symbol, right_symbol = symbols[left], symbols[right]
        if left_symbol.freeze or right_symbol.freeze then return end
        if left_symbol.piece == "" or right_symbol.piece == "" then return end
        local piece = left_symbol.piece .. right_symbol.piece
        local id = bpe_lookup(self, piece)
        if id == nil then return end
        bpe_heap_push(heap, { score = self._scores[id], left = left, right = right, size = #piece })
        if self._types[id] == "unused" then
            reverse_merge[piece] = { left_symbol.piece, right_symbol.piece }
        end
    end
    for i = 1, #symbols - 1 do add_pair(i, i + 1) end
    -- SentencePiece BPE SampleEncode skips the entire merge loop when
    -- alpha >= 1, but still retains the initial UNUSED resegmentation map.
    if dropout == nil or dropout.alpha < 1.0 then
        while #heap > 0 do
            local top = bpe_heap_pop(heap)
            local left_symbol, right_symbol = symbols[top.left], symbols[top.right]
            if left_symbol.piece ~= "" and right_symbol.piece ~= ""
                and #left_symbol.piece + #right_symbol.piece == top.size then
                if dropout == nil or dropout.skip == nil or not dropout.skip() then
                    left_symbol.piece = left_symbol.piece .. right_symbol.piece
                    left_symbol.next = right_symbol.next
                    if right_symbol.next ~= -1 then symbols[right_symbol.next].prev = top.left end
                    right_symbol.piece = ""
                    add_pair(left_symbol.prev, top.left)
                    add_pair(top.left, left_symbol.next)
                end
            end
        end
    end
    local result = {}
    local function resegment(piece, depth)
        local id = self._token_to_id[piece]
        local kind = id ~= nil and self._types[id] or nil
        if depth > 100 then
            result[#result + 1] = { piece = piece, id = id }
            return
        end
        if id == nil or id == self._unknown_id or kind == nil
            or (kind ~= "normal" and kind ~= "user_defined" and kind ~= "unused") then
            result[#result + 1] = { piece = piece, id = self._unknown_id }
            return
        end
        if kind ~= "unused" then
            result[#result + 1] = { piece = piece, id = id }
            return
        end
        local parts = reverse_merge[piece]
        if parts == nil then
            result[#result + 1] = { piece = piece, id = self._unknown_id }
            return
        end
        resegment(parts[1], depth + 1)
        resegment(parts[2], depth + 1)
    end
    local cursor = 1
    while cursor ~= -1 and cursor <= #symbols do
        local piece = symbols[cursor].piece
        if piece ~= "" then resegment(piece, 0) end
        cursor = symbols[cursor].next
    end
    return result
end

local function postprocess_items(self, result, unk_piece)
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
                if unk_piece then
                    tokens[#tokens + 1] = self._trainer.unk_piece
                else
                    tokens[#tokens + 1] = item.piece
                end
            elseif not unk_piece then
                tokens[#tokens] = tokens[#tokens] .. item.piece
            end
        else
            ids[#ids + 1] = id
            tokens[#tokens + 1] = self._pieces[id]
        end
        previous_unknown = is_unknown
    end
    return ids, tokens
end

local function encode_result(self, normalized)
    local model_type = self._trainer.model_type
    if model_type == "unigram" then
        return run_unigram(self, normalized)
    elseif model_type == "bpe" then
        return run_bpe(self, normalized)
    elseif model_type == "word" then
        return run_word(self, normalized)
    end
    return run_char(self, normalized)
end

local function encode_content(self, text, unk_piece)
    local normalized = normalize_text(self._normalizer, text)
    local result = encode_result(self, normalized)
    local ids, tokens = postprocess_items(self, result, unk_piece)
    return ids, tokens, normalized
end

local function encode_with_offsets(self, normalized, norm_map, byte_to_char, unk_piece)
    local result = encode_result(self, normalized)
    local ids, tokens, offsets = {}, {}, {}
    local previous_unknown = false
    local normalized_pos = 0
    for _, item in ipairs(result) do
        local norm_end = normalized_pos + #item.piece
        local orig_start = norm_map[normalized_pos + 1] or 0
        local orig_end = norm_map[norm_end + 1] or orig_start
        local begin_char = byte_to_char[orig_start] or 0
        local end_char = byte_to_char[orig_end] or begin_char
        normalized_pos = norm_end
        local id = item.id
        local kind = id ~= nil and self._types[id] or nil
        local is_unknown = id == nil or kind == "unknown" or id == self._unknown_id
        if is_unknown and self._byte_fallback then
            for pos = 1, #item.piece do
                local byte = item.piece:byte(pos)
                local byte_id = assert(self._byte_ids[byte + 1], "SentencePiece byte piece is missing")
                ids[#ids + 1] = byte_id
                tokens[#tokens + 1] = self._pieces[byte_id]
                if pos == #item.piece then
                    offsets[#offsets + 1] = { begin_offset = begin_char, end_offset = end_char }
                else
                    offsets[#offsets + 1] = { begin_offset = begin_char, end_offset = begin_char }
                end
            end
        elseif is_unknown then
            if not previous_unknown then
                if self._unknown_id ~= nil then ids[#ids + 1] = self._unknown_id end
                tokens[#tokens + 1] = unk_piece and self._trainer.unk_piece or item.piece
                offsets[#offsets + 1] = { begin_offset = begin_char, end_offset = end_char }
            else
                offsets[#offsets].end_offset = end_char
                if not unk_piece then tokens[#tokens] = tokens[#tokens] .. item.piece end
            end
        else
            ids[#ids + 1] = id
            tokens[#tokens + 1] = self._pieces[id]
            offsets[#offsets + 1] = { begin_offset = begin_char, end_offset = end_char }
        end
        previous_unknown = is_unknown
    end
    return ids, tokens, offsets
end

local function nbest_heap_push(heap, value)
    heap[#heap + 1] = value
    local index = #heap
    while index > 1 do
        local parent = math.floor(index / 2)
        local a, b = heap[index], heap[parent]
        local better = a.fx > b.fx or (a.fx == b.fx and a.seq < b.seq)
        if not better then break end
        heap[index], heap[parent] = heap[parent], heap[index]
        index = parent
    end
end

local function nbest_heap_pop(heap)
    local top = heap[1]
    local last = table.remove(heap)
    if #heap > 0 then
        heap[1] = last
        local index = 1
        while true do
            local left, right, best = index * 2, index * 2 + 1, index
            local function better(i, j)
                local a, b = heap[i], heap[j]
                return a.fx > b.fx or (a.fx == b.fx and a.seq < b.seq)
            end
            if left <= #heap and better(left, best) then best = left end
            if right <= #heap and better(right, best) then best = right end
            if best == index then break end
            heap[index], heap[best] = heap[best], heap[index]
            index = best
        end
    end
    return top
end

local function unigram_lattice(self, normalized)
    if normalized == "" then
        return { length = 0, start_nodes = {}, end_nodes = {} }
    end
    local chars, char_starts, char_at_byte = {}, {}, {}
    local byte_pos, char_count = 1, 0
    while byte_pos <= #normalized do
        local text, length, valid = decode_utf8_at(normalized, byte_pos)
        if not valid or length == 0 then length = 1 end
        char_count = char_count + 1
        chars[char_count] = normalized:sub(byte_pos, byte_pos + length - 1)
        char_starts[char_count] = byte_pos
        for offset = byte_pos, byte_pos + length - 1 do char_at_byte[offset] = char_count end
        byte_pos = byte_pos + length
    end
    local length = char_count
    local start_nodes, end_nodes = {}, {}
    local bos = { is_bos = true, start_pos = 0, score = 0.0 }
    local eos = { is_eos = true, start_pos = length, score = 0.0 }
    end_nodes[0] = { bos }
    local unk_score = self._min_score - K_UNK_PENALTY
    for begin_pos = 0, length - 1 do
        local nodes, has_single = {}, false
        local start_byte = char_starts[begin_pos + 1]
        local node = self._trie
        local cursor = start_byte
        local function insert(edge)
            nodes[#nodes + 1] = edge
            local ending = end_nodes[edge.finish]
            if ending == nil then
                ending = {}
                end_nodes[edge.finish] = ending
            end
            ending[#ending + 1] = edge
        end
        while cursor <= #normalized do
            local child = node.children[normalized:byte(cursor)]
            if child == nil then break end
            node = child
            if node.id ~= nil then
                local id = node.id
                local kind = self._types[id]
                local end_pos = char_at_byte[cursor]
                local piece_chars = end_pos - begin_pos
                if piece_chars > 0 and (kind == "normal" or kind == "user_defined") then
                    local score = kind == "user_defined" and (0.1 * (piece_chars - 1)) or self._scores[id]
                    insert({ piece = normalized:sub(start_byte, cursor), id = id, score = score,
                        start_pos = begin_pos, finish = end_pos })
                    if piece_chars == 1 then has_single = true end
                end
            end
            cursor = cursor + 1
        end
        if not has_single then
            insert({ piece = chars[begin_pos + 1], id = self._unknown_id,
                score = unk_score, start_pos = begin_pos, finish = begin_pos + 1 })
        end
        start_nodes[begin_pos] = nodes
    end
    return { length = length, start_nodes = start_nodes, end_nodes = end_nodes, bos = bos, eos = eos }
end

local function unigram_nbest(self, normalized, nbest_size)
    if normalized == "" then
        return { { items = {}, score = 0.0 } }
    end
    if nbest_size <= 1 then
        return { { items = run_unigram(self, normalized), score = 0.0 } }
    end
    local lattice = unigram_lattice(self, normalized)
    local length = lattice.length
    local start_nodes = lattice.start_nodes
    local best = { [length] = 0.0 }
    for position = length - 1, 0, -1 do
        local maximum = -math.huge
        for _, edge in ipairs(start_nodes[position]) do
            local candidate = edge.score + best[edge.finish]
            if candidate > maximum then maximum = candidate end
        end
        best[position] = maximum
    end
    local heap, results, sequence = {}, {}, 1
    nbest_heap_push(heap, { pos = 0, gx = 0.0, fx = best[0], seq = sequence, path = {} })
    while #heap > 0 and #results < nbest_size do
        local top = nbest_heap_pop(heap)
        if top.pos == length then
            local items = {}
            for index = 1, #top.path do
                local edge = top.path[index]
                items[index] = { piece = edge.piece, id = edge.id }
            end
            results[#results + 1] = { items = items, score = top.gx }
        else
            for _, edge in ipairs(start_nodes[top.pos]) do
                local path = {}
                for index = 1, #top.path do path[index] = top.path[index] end
                path[#path + 1] = edge
                local gx = top.gx + edge.score
                sequence = sequence + 1
                nbest_heap_push(heap, { pos = edge.finish, gx = gx, fx = gx + best[edge.finish],
                    seq = sequence, path = path })
            end
        end
    end
    return results
end

return {
    make_trie = make_trie,
    trie_insert = trie_insert,
    encode_content = encode_content,
    encode_result = encode_result,
    postprocess_items = postprocess_items,
    encode_with_offsets = encode_with_offsets,
    run_bpe = run_bpe,
    unigram_lattice = unigram_lattice,
    unigram_nbest = unigram_nbest,
}
