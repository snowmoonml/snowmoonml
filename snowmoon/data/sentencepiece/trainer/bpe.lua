-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- SentencePiece v0.2.3 BPE trainer (standard required-chars mode).
-- Mirrors bpe_model_trainer.cc symbol cache, occurrence positions, incremental
-- frequency resets, and priority-queue merge acceptance; auto_character_coverage
-- global-search pruning is rejected by trainer/core.lua.

local core = require("snowmoon.data.sentencepiece.trainer.core")

local bpe = {}

local function priority_above(left, right)
    if left.freq ~= right.freq then return left.freq > right.freq end
    if left.symbol.char_len ~= right.symbol.char_len then
        return left.symbol.char_len < right.symbol.char_len
    end
    if left.symbol.piece ~= right.symbol.piece then
        return left.symbol.piece < right.symbol.piece
    end
    return false
end

local function heap_push(heap, value)
    heap[#heap + 1] = value
    local index = #heap
    while index > 1 do
        local parent = math.floor(index / 2)
        if not priority_above(heap[index], heap[parent]) then break end
        heap[index], heap[parent] = heap[parent], heap[index]
        index = parent
    end
end

local function heap_pop(heap)
    local top = heap[1]
    local last = table.remove(heap)
    if #heap > 0 then
        heap[1] = last
        local index = 1
        while true do
            local left, right, best = index * 2, index * 2 + 1, index
            if left <= #heap and priority_above(heap[left], heap[best]) then best = left end
            if right <= #heap and priority_above(heap[right], heap[best]) then best = right end
            if best == index then break end
            heap[index], heap[best] = heap[best], heap[index]
            index = best
        end
    end
    return top
end

local function fenwick_new(size)
    local tree = {}
    for index = 1, size do tree[index] = 0 end
    return { size = size, tree = tree }
end

local function fenwick_add(fenwick, index, value)
    local cursor = index + 1
    while cursor <= fenwick.size do
        fenwick.tree[cursor] = fenwick.tree[cursor] + value
        cursor = cursor + (cursor & -cursor)
    end
end

local function fenwick_query(fenwick, index)
    if index < 0 or fenwick.size == 0 then return 0 end
    if index > fenwick.size - 1 then index = fenwick.size - 1 end
    local total, cursor = 0, index + 1
    while cursor > 0 do
        total = total + fenwick.tree[cursor]
        cursor = cursor - (cursor & -cursor)
    end
    return total
end

local function fenwick_find(fenwick, target)
    if target <= 0 then return -1 end
    local index, step = 0, 1
    while step <= fenwick.size do step = step * 2 end
    while step > 0 do
        local next_index = index + step
        if next_index <= fenwick.size and fenwick.tree[next_index] < target then
            index = next_index
            target = target - fenwick.tree[index]
        end
        step = math.floor(step / 2)
    end
    return math.min(index, fenwick.size - 1)
end

local function global_search_pieces(context, sentences, candidates, target_final)
    local required = context.required_chars
    local char_counts = {}
    for _, sentence in ipairs(sentences) do
        for _, entry in ipairs(core.decode_codepoints(sentence.text, "SentencePiece training text", false)) do
            char_counts[entry.char] = (char_counts[entry.char] or 0) + sentence.weight
        end
    end
    local candidate_chars = {}
    for index, candidate in ipairs(candidates) do
        local chars = {}
        for _, entry in ipairs(core.decode_codepoints(candidate.piece, "SentencePiece training candidate", false)) do
            chars[#chars + 1] = { char = entry.char, codepoint = entry.codepoint }
        end
        candidate_chars[index] = chars
    end
    local single = {}
    for char, count in pairs(char_counts) do
        local entry = core.decode_codepoints(char, "SentencePiece training character", false)[1]
        if required[entry.codepoint] == nil then
            local byte_length = #char
            if byte_length >= 2 then
                local gain = count * (byte_length - 1)
                if gain > 0 then
                    single[#single + 1] = { char = char, codepoint = entry.codepoint,
                        gain = gain, count = count }
                end
            end
        end
    end
    table.sort(single, function(left, right)
        if left.gain ~= right.gain then return left.gain > right.gain end
        if left.count ~= right.count then return left.count > right.count end
        return left.codepoint < right.codepoint
    end)
    local char_rank = {}
    for index, item in ipairs(single) do char_rank[item.char] = index - 1 end
    local merge_prefix = { [0] = 0 }
    for index, candidate in ipairs(candidates) do
        merge_prefix[index] = merge_prefix[index - 1] + candidate.freq
    end
    local budget = target_final
    local available_chars = fenwick_new(#single)
    local available_gains = fenwick_new(#single)
    for index, item in ipairs(single) do
        fenwick_add(available_chars, index - 1, 1)
        fenwick_add(available_gains, index - 1, item.gain)
    end
    local best = { total_gain = -math.huge, k = 0, single = 0 }
    local subword_chars = {}
    local subword_char_count, subword_char_gain = 0, 0
    for k = 0, #candidates do
        if k + subword_char_count <= budget then
            local remaining_slots = budget - k - subword_char_count
            local available = fenwick_query(available_chars, #single - 1)
            local num_single = math.min(remaining_slots, available)
            local single_gain = 0
            if num_single > 0 then
                local rank = fenwick_find(available_chars, num_single)
                single_gain = fenwick_query(available_gains, rank)
            end
            local total_gain = merge_prefix[k] + subword_char_gain + single_gain
            if total_gain >= best.total_gain then
                best = { total_gain = total_gain, k = k, single = num_single }
            end
        end
        if k < #candidates then
            for _, entry in ipairs(candidate_chars[k + 1]) do
                if required[entry.codepoint] == nil and not subword_chars[entry.char] then
                    subword_chars[entry.char] = true
                    subword_char_count = subword_char_count + 1
                    local rank = char_rank[entry.char]
                    if rank ~= nil then
                        fenwick_add(available_chars, rank, -1)
                        fenwick_add(available_gains, rank, -single[rank + 1].gain)
                        subword_char_gain = subword_char_gain + single[rank + 1].gain
                    end
                end
            end
        end
    end
    local selected_subword_chars, selected_codepoints = {}, {}
    for index = 1, best.k do
        for _, entry in ipairs(candidate_chars[index]) do
            if required[entry.codepoint] == nil and not selected_subword_chars[entry.char] then
                selected_subword_chars[entry.char] = true
                selected_codepoints[#selected_codepoints + 1] = entry
            end
        end
    end
    table.sort(selected_codepoints, function(left, right) return left.codepoint < right.codepoint end)
    local selected_single = {}
    for _, item in ipairs(single) do
        if #selected_single >= best.single then break end
        if not selected_subword_chars[item.char] then selected_single[#selected_single + 1] = item.char end
    end
    local final_pieces = {}
    local function append(piece)
        final_pieces[#final_pieces + 1] = { piece = piece, score = -#final_pieces }
    end
    for index = 1, best.k do append(candidates[index].piece) end
    for _, entry in ipairs(selected_codepoints) do append(entry.char) end
    for _, char in ipairs(selected_single) do append(char) end
    for _, entry in ipairs(context.required_sorted) do append(entry.char) end
    return final_pieces
end

function bpe.train(context)
    local cfg = context.cfg
    local sentences = context.sentences
    if cfg.split_by_whitespace then
        sentences = core.split_sentences_by_whitespace(context)
    end
    local required = context.required_chars
    local char_symbols, pair_cache = {}, {}
    local symbols_sentences = {}
    local next_id = 0

    local function get_char_symbol(codepoint, char)
        local symbol = char_symbols[codepoint]
        if symbol ~= nil then return symbol end
        local required_entry = required[codepoint]
        local frequency = required_entry and required_entry.count > 0 and required_entry.count or 1
        next_id = next_id + 1
        symbol = {
            id = next_id, piece = char, char_len = 1, is_unk = codepoint == core.K_UNK_CP,
            freq = frequency, active = true, pending = false, needs_recomputation = true,
            positions = {},
        }
        char_symbols[codepoint] = symbol
        return symbol
    end

    local function get_pair_symbol(left, right)
        if left == nil or right == nil or left == false or right == false
            or left.is_unk or right.is_unk then
            return nil
        end
        local row = pair_cache[left]
        if row ~= nil then
            local cached = row[right]
            if cached ~= nil then return cached end
        end
        local piece = left.piece .. right.piece
        if not core.is_valid_piece(cfg, piece) then return nil end
        next_id = next_id + 1
        local symbol = {
            id = next_id, piece = piece, char_len = left.char_len + right.char_len,
            left = left, right = right, is_unk = false, freq = 0,
            active = true, pending = false, needs_recomputation = true, positions = {},
        }
        if row == nil then
            row = {}
            pair_cache[left] = row
        end
        row[right] = symbol
        return symbol
    end

    local function erase_pair_cache(symbol)
        local row = pair_cache[symbol.left]
        if row ~= nil and row[symbol.right] == symbol then row[symbol.right] = nil end
    end

    local function compute_freq(symbol)
        if not symbol.needs_recomputation then return end
        if symbol.freq == 0 then symbol.positions = {} end
        symbol.needs_recomputation = false
    end

    local function get_next_index(row, index)
        for position = index + 1, #row do
            local symbol = row[position]
            if symbol ~= nil and symbol ~= false then return position end
        end
        return -1
    end

    local function get_prev_index(row, index)
        for position = index - 1, 1, -1 do
            local symbol = row[position]
            if symbol ~= nil and symbol ~= false then return position end
        end
        return -1
    end

    local pending_queue = {}
    local function add_new_pair(sid, left, right)
        if left == -1 or right == -1 then return end
        local symbols_row = symbols_sentences[sid]
        local symbol = get_pair_symbol(symbols_row[left], symbols_row[right])
        if symbol == nil then return end
        symbol.positions[#symbol.positions + 1] = { sid = sid, left = left, right = right }
        symbol.freq = symbol.freq + sentences[sid].weight
        if not symbol.pending then
            symbol.pending = true
            pending_queue[#pending_queue + 1] = symbol
        end
    end

    local function reset_freq(sid, left, right, best)
        if left == -1 or right == -1 then return end
        local symbols_row = symbols_sentences[sid]
        local symbol = get_pair_symbol(symbols_row[left], symbols_row[right])
        if symbol ~= nil and symbol ~= best then
            symbol.freq = symbol.freq - sentences[sid].weight
            symbol.needs_recomputation = true
        end
    end

    -- Initialize character symbols and sentence symbol rows.
    if not cfg.auto_character_coverage then
        for codepoint, entry in pairs(required) do get_char_symbol(codepoint, entry.char) end
    else
        for _, sentence in ipairs(sentences) do
            for _, entry in ipairs(core.decode_codepoints(sentence.text, "SentencePiece training text", false)) do
                get_char_symbol(entry.codepoint, entry.char)
            end
        end
    end
    get_char_symbol(core.K_UNK_CP, core.K_UNK_SYMBOL)
    get_char_symbol(core.K_BOUNDARY_CP, core.K_BOUNDARY_SYMBOL)
    for sid, sentence in ipairs(sentences) do
        local row = {}
        for _, entry in ipairs(core.decode_codepoints(sentence.text, "SentencePiece training text", false)) do
            row[#row + 1] = get_char_symbol(entry.codepoint, entry.char)
        end
        symbols_sentences[sid] = row
    end

    -- Initial bigrams, aggregated in occurrence order.
    for sid, sentence in ipairs(sentences) do
        local row = symbols_sentences[sid]
        for position = 2, #row do
            local left, right = row[position - 1], row[position]
            if not left.is_unk and not right.is_unk then
                local symbol = get_pair_symbol(left, right)
                if symbol ~= nil then
                    symbol.positions[#symbol.positions + 1] =
                        { sid = sid, left = position - 1, right = position }
                    symbol.freq = symbol.freq + sentence.weight
                    if not symbol.pending then
                        symbol.pending = true
                        pending_queue[#pending_queue + 1] = symbol
                    end
                end
            end
        end
    end

    local heap = {}
    for _, symbol in ipairs(pending_queue) do
        symbol.pending = false
        compute_freq(symbol)
        heap_push(heap, { freq = symbol.freq, symbol = symbol })
    end
    pending_queue = {}

    local target_final = cfg.vocab_size - context.meta_count
    assert(cfg.auto_character_coverage or target_final >= #context.required_sorted,
        ("Vocabulary size is smaller than required_chars. %d vs %d. Increase vocab_size or decrease character_coverage with --character_coverage option.")
            :format(cfg.vocab_size, #context.required_sorted + context.meta_count))
    local merge_target = cfg.auto_character_coverage and target_final
        or (target_final - #context.required_sorted)
    local duplicate_pieces, merge_candidates = {}, {}

    while #merge_candidates < merge_target do
        local best = nil
        while #heap > 0 do
            local entry = heap_pop(heap)
            local symbol = entry.symbol
            if not symbol.active then
                -- stale inactive entry
            elseif symbol.needs_recomputation then
                compute_freq(symbol)
                heap_push(heap, { freq = symbol.freq, symbol = symbol })
            elseif entry.freq ~= symbol.freq then
                -- stale frequency entry
            else
                best = symbol
                break
            end
        end
        if best == nil then break end
        if duplicate_pieces[best.piece] then
            erase_pair_cache(best)
            best.active = false
            best.positions = {}
        else
            duplicate_pieces[best.piece] = true
            merge_candidates[#merge_candidates + 1] = { piece = best.piece, freq = best.freq, score = best.freq }
            for _, position in ipairs(best.positions) do
                local row = symbols_sentences[position.sid]
                if row[position.left] == best.left and row[position.right] == best.right then
                    local next_index = get_next_index(row, position.right)
                    local prev_index = get_prev_index(row, position.left)
                    reset_freq(position.sid, prev_index, position.left, best)
                    reset_freq(position.sid, position.right, next_index, best)
                    row[position.left] = best
                    row[position.right] = false
                    add_new_pair(position.sid, prev_index, position.left)
                    add_new_pair(position.sid, position.left, next_index)
                end
            end
            erase_pair_cache(best)
            best.active = false
            best.positions = {}
            for _, symbol in ipairs(pending_queue) do
                symbol.pending = false
                if symbol.active then
                    compute_freq(symbol)
                    heap_push(heap, { freq = symbol.freq, symbol = symbol })
                end
            end
            pending_queue = {}
        end
    end

    local final_pieces = {}
    if cfg.auto_character_coverage then
        final_pieces = global_search_pieces(context, sentences, merge_candidates, target_final)
    else
        for _, candidate in ipairs(merge_candidates) do
            final_pieces[#final_pieces + 1] = {
                piece = candidate.piece, score = -#final_pieces,
            }
        end
        for _, entry in ipairs(context.required_sorted) do
            final_pieces[#final_pieces + 1] = { piece = entry.char, score = -#final_pieces }
        end
    end
    return core.finalize(context, final_pieces)
end

return bpe
