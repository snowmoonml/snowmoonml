-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Unigram training lattice primitives matching SentencePiece v0.2.3
-- unigram_model.cc Lattice (PopulateNodes, Viterbi, Forward/Backward,
-- PopulateMarginal, NBest). Piece IDs are zero-based internal training IDs;
-- unknown nodes use ID 0 like TrainerModel's default unk_id_, matching C++.

local dtype = require("snowmoon.core.dtype")
local format = require("snowmoon.data.sentencepiece.format")

local lattice_module = {}

local K_UNK_PENALTY = format.K_UNK_PENALTY

local function f32(value)
    return dtype.scalar(value)
end

local function log1p(x)
    if x ~= x or x <= -1 then return 0 / 0 end
    if math.abs(x) < 1e-5 then
        return x - x * x / 2 + x * x * x / 3 - x * x * x * x / 4
    end
    return math.log(1 + x)
end

local function log_sum_exp(x, y, first)
    if first then return y end
    local vmin, vmax = math.min(x, y), math.max(x, y)
    local result
    if vmax > vmin + 50 then
        result = vmax
    else
        result = f32(vmax + log1p(math.exp(vmin - vmax)))
    end
    return result
end

local function build_model(pieces)
    local model = { pieces = {}, scores = {}, piece_to_id = {}, min_score = math.huge,
        unknown_id = 0, trie = { children = {} } }
    for index = 1, #pieces do
        local piece, score = pieces[index].piece, f32(pieces[index].score)
        model.pieces[index] = piece
        model.scores[index] = score
        model.piece_to_id[piece] = index - 1
        if score < model.min_score then model.min_score = score end
        local node = model.trie
        for byte_index = 1, #piece do
            local byte = piece:byte(byte_index)
            local child = node.children[byte]
            if child == nil then
                child = { children = {} }
                node.children[byte] = child
            end
            node = child
        end
        node.id = index - 1
    end
    return model
end

local function populate_nodes(model, normalized)
    if normalized == "" then
        local bos = { is_bos = true, pos = 0, score = 0.0, backtrace_score = 0.0 }
        local eos = { is_eos = true, pos = 0, score = 0.0, backtrace_score = 0.0 }
        return { length = 0, begin_nodes = { [0] = { eos } }, end_nodes = { [0] = { bos } },
            bos = bos, eos = eos }
    end
    local chars, char_starts, char_at_byte = {}, {}, {}
    local byte_pos, char_count = 1, 0
    while byte_pos <= #normalized do
        local char, length, valid = format.decode_utf8_at(normalized, byte_pos)
        if not valid or length == 0 then char, length = format.K_REPLACEMENT, 1 end
        char_count = char_count + 1
        chars[char_count] = normalized:sub(byte_pos, byte_pos + length - 1)
        char_starts[char_count] = byte_pos
        for offset = byte_pos, byte_pos + length - 1 do char_at_byte[offset] = char_count end
        byte_pos = byte_pos + length
    end
    local length = char_count
    local begin_nodes, end_nodes = {}, {}
    local bos = { is_bos = true, pos = 0, score = 0.0, backtrace_score = 0.0 }
    local eos = { is_eos = true, pos = length, score = 0.0, backtrace_score = 0.0 }
    begin_nodes[length] = { eos }
    end_nodes[0] = { bos }
    local unknown_score = f32(model.min_score - K_UNK_PENALTY)
    for begin_pos = 0, length - 1 do
        local nodes, has_single = {}, false
        local start_byte = char_starts[begin_pos + 1]
        local node = model.trie
        local cursor = start_byte
        local function insert(edge)
            edge.pos = begin_pos
            edge.finish = edge.finish or (begin_pos + 1)
            edge.length = edge.finish - begin_pos
            nodes[#nodes + 1] = edge
            local ending = end_nodes[edge.finish]
            if ending == nil then ending = {}; end_nodes[edge.finish] = ending end
            ending[#ending + 1] = edge
        end
        begin_nodes[begin_pos] = nodes
        while cursor <= #normalized do
            local child = node.children[normalized:byte(cursor)]
            if child == nil then break end
            node = child
            if node.id ~= nil then
                local id = node.id
                local end_pos = char_at_byte[cursor]
                local piece_chars = end_pos - begin_pos
                if piece_chars > 0 then
                    insert({ piece = normalized:sub(start_byte, cursor), id = id,
                        score = model.scores[id + 1], finish = end_pos })
                    if piece_chars == 1 then has_single = true end
                end
            end
            cursor = cursor + 1
        end
        if not has_single then
            insert({ piece = chars[begin_pos + 1], id = model.unknown_id,
                score = unknown_score, finish = begin_pos + 1 })
        end
    end
    return { length = length, begin_nodes = begin_nodes, end_nodes = end_nodes,
        bos = bos, eos = eos }
end

local function viterbi(lattice)
    local length = lattice.length
    if length == 0 then return {}, 0.0 end
    lattice.bos.backtrace_score = 0.0
    for pos = 0, length do
        local rnodes = lattice.begin_nodes[pos] or {}
        local lnodes = lattice.end_nodes[pos] or {}
        for _, rnode in ipairs(rnodes) do
            rnode.prev = nil
            local best_score, best_node = 0.0, nil
            for _, lnode in ipairs(lnodes) do
                local score = f32((lnode.backtrace_score or 0.0) + rnode.score)
                if best_node == nil or score > best_score then
                    best_node, best_score = lnode, score
                end
            end
            rnode.prev = best_node
            rnode.backtrace_score = best_score
        end
    end
    local eos = lattice.eos
    if eos.prev == nil then return {}, 0.0 end
    local reversed = {}
    local node = eos.prev
    local steps = 0
    while node ~= nil and node.prev ~= nil do
        reversed[#reversed + 1] = node
        node = node.prev
        steps = steps + 1
        assert(steps <= length + 1, "SentencePiece training Viterbi cycle")
    end
    local path = {}
    for index = #reversed, 1, -1 do path[#path + 1] = reversed[index] end
    return path, eos.backtrace_score
end

local function forward_algorithm(lattice)
    local alpha = {}
    for pos = 0, lattice.length do
        local rnodes = lattice.begin_nodes[pos] or {}
        local lnodes = lattice.end_nodes[pos] or {}
        for _, rnode in ipairs(rnodes) do
            local value = 0.0
            for index, lnode in ipairs(lnodes) do
                local term = f32(lnode.score + (alpha[lnode] or 0.0))
                value = log_sum_exp(value, term, index == 1)
            end
            alpha[rnode] = value
        end
    end
    return alpha
end

local function backward_algorithm(lattice)
    local beta = {}
    for pos = lattice.length, 0, -1 do
        local lnodes = lattice.end_nodes[pos] or {}
        local rnodes = lattice.begin_nodes[pos] or {}
        for _, lnode in ipairs(lnodes) do
            local value = 0.0
            for index, rnode in ipairs(rnodes) do
                local term = f32(rnode.score + (beta[rnode] or 0.0))
                value = log_sum_exp(value, term, index == 1)
            end
            beta[lnode] = value
        end
    end
    return beta
end

local function populate_marginal(lattice, frequency, expected)
    local alpha = forward_algorithm(lattice)
    local beta = backward_algorithm(lattice)
    local eos = lattice.eos
    local z = alpha[eos] or 0.0
    local freq = f32(frequency)
    for pos = 0, lattice.length - 1 do
        for _, node in ipairs(lattice.begin_nodes[pos] or {}) do
            if node.id >= 0 then
                local value = f32(f32(f32((alpha[node] or 0.0) + node.score)
                    + (beta[node] or 0.0)) - z)
                local add = freq * math.exp(value)
                local index = node.id + 1
                expected[index] = f32((expected[index] or 0.0) + add)
            end
        end
    end
    return z
end

local function heap_push(heap, value)
    heap[#heap + 1] = value
    local index = #heap
    local function above(a, b)
        if a.fx ~= b.fx then return a.fx > b.fx end
        return a.seq < b.seq
    end
    while index > 1 do
        local parent = math.floor(index / 2)
        if not above(heap[index], heap[parent]) then break end
        heap[index], heap[parent] = heap[parent], heap[index]
        index = parent
    end
end

local function heap_pop(heap)
    local top = heap[1]
    local last = table.remove(heap)
    local function above(a, b)
        if a.fx ~= b.fx then return a.fx > b.fx end
        return a.seq < b.seq
    end
    if #heap > 0 then
        heap[1] = last
        local index = 1
        while true do
            local left, right, best = index * 2, index * 2 + 1, index
            if left <= #heap and above(heap[left], heap[best]) then best = left end
            if right <= #heap and above(heap[right], heap[best]) then best = right end
            if best == index then break end
            heap[index], heap[best] = heap[best], heap[index]
            index = best
        end
    end
    return top
end

local function nbest(lattice, count)
    if count < 1 or lattice.length == 0 then return {} end
    viterbi(lattice)
    local sequence = 1
    local heap = {}
    heap_push(heap, { node = lattice.eos, next = nil, gx = 0.0,
        fx = lattice.eos.backtrace_score or 0.0, seq = sequence })
    local results = {}
    local steps = 0
    while #heap > 0 and #results < count do
        steps = steps + 1
        assert(steps < 1000000, "SentencePiece training N-best search limit exceeded")
        local top = heap_pop(heap)
        local node = top.node
        if node == lattice.bos then
            local path = {}
            local cursor = top.next
            while cursor ~= nil and cursor.next ~= nil do
                path[#path + 1] = cursor.node
                if #path > lattice.length then
                    error("SentencePiece training N-best cycle", 0)
                end
                cursor = cursor.next
            end
            results[#results + 1] = { path = path, score = top.fx }
        else
            local predecessors = lattice.end_nodes[node.pos] or {}
            for index = 1, #predecessors do
                local lnode = predecessors[index]
                sequence = sequence + 1
                heap_push(heap, {
                    node = lnode, next = top,
                    gx = f32(lnode.score + top.gx),
                    fx = f32((lnode.backtrace_score or 0.0) + top.gx),
                    seq = sequence,
                })
            end
        end
    end
    return results
end

lattice_module.f32 = f32
lattice_module.build_model = build_model
lattice_module.populate_nodes = populate_nodes
lattice_module.viterbi = viterbi
lattice_module.forward_algorithm = forward_algorithm
lattice_module.backward_algorithm = backward_algorithm
lattice_module.populate_marginal = populate_marginal
lattice_module.nbest = nbest

return lattice_module
