-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- SentencePiece v0.2.3 Unigram trainer:
-- corpus seed extraction (all-chars + suffix-array LCP interval candidates),
-- discrete-pruning EM with Digamma M-step, N-best loss pruning, unreachable
-- Viterbi-shadow pruning, required-char/min-score finalization, and model state
-- output through trainer/core.lua. Identity normalization only.

local bit = require("bit")
local core = require("snowmoon.data.sentencepiece.trainer.core")
local lattice_lib = require("snowmoon.data.sentencepiece.trainer.unigram_lattice")

local unigram = {}
local f32 = lattice_lib.f32

local function digamma(x)
    local result, value = 0.0, x
    while value < 7 do
        result = result - 1 / value
        value = value + 1
    end
    value = value - 0.5
    local xx = 1.0 / value
    local xx2 = xx * xx
    local xx4 = xx2 * xx2
    result = result + math.log(value) + (1.0 / 24.0) * xx2
        - (7.0 / 960.0) * xx4 + (31.0 / 8064.0) * xx4 * xx2
        - (127.0 / 30720.0) * xx4 * xx4
    return result
end

local function sorted_by_value(map, key_tie)
    local entries = {}
    for key, value in pairs(map) do entries[#entries + 1] = { key = key, value = value } end
    table.sort(entries, function(left, right)
        if left.value ~= right.value then return left.value > right.value end
        return left.key < right.key
    end)
    return entries
end

local function to_log_prob(pieces)
    local sum = 0.0
    for _, entry in ipairs(pieces) do sum = sum + entry.score end
    local logsum = math.log(sum)
    for _, entry in ipairs(pieces) do
        entry.score = f32(math.log(entry.score) - logsum)
    end
    return pieces
end

local function suffix_array(text)
    local n = #text
    local sa, rank = {}, {}
    for index = 0, n - 1 do
        sa[index + 1] = index
        rank[index] = text:byte(index + 1)
    end
    local step = 1
    while step < n do
        local function get_keys(index)
            local first = rank[index]
            local second = index + step < n and rank[index + step] or -1
            return first, second
        end
        table.sort(sa, function(left, right)
            local l1, l2 = get_keys(left)
            local r1, r2 = get_keys(right)
            if l1 ~= r1 then return l1 < r1 end
            if l2 ~= r2 then return l2 < r2 end
            return left < right
        end)
        local next_rank = {}
        local current = 0
        next_rank[sa[1]] = 0
        local previous = sa[1]
        local p1, p2 = get_keys(previous)
        for index = 2, n do
            local suffix = sa[index]
            local s1, s2 = get_keys(suffix)
            if s1 ~= p1 or s2 ~= p2 then current = current + 1 end
            next_rank[suffix] = current
            previous, p1, p2 = suffix, s1, s2
        end
        rank = next_rank
        if current == n - 1 then break end
        step = step * 2
    end
    return sa
end

local function lcp_array(text, sa)
    local n = #sa
    local rank, lcp = {}, {}
    for index = 1, n do rank[sa[index]] = index - 1 end
    lcp[0] = 0
    local height = 0
    for index = 0, n - 1 do
        local r = rank[index]
        if r == 0 then
            height = 0
        else
            local previous = sa[r]
            while index + height < n and previous + height < n
                and text:byte(index + height + 1) == text:byte(previous + height + 1) do
                height = height + 1
            end
            lcp[r] = height
            if height > 0 then height = height - 1 end
        end
    end
    return lcp
end

local function extract_seed_candidates(context, effective_seed_size, chunk_limit)
    local cfg = context.cfg
    chunk_limit = chunk_limit or (500 * 1024 * 1024)
    local frequency = {}
    local frequency_count = 0
    local function process_chunk(text)
        local n = #text
        if n == 0 then return end
        local sa = suffix_array(text)
        local lcp = lcp_array(text, sa)
        local function add_candidate(offset, depth, freq)
            if depth <= 1 or freq < 2 then return end
            if offset < 0 or offset + depth > n then return end
            local start_byte = text:byte(offset + 1)
            if bit.band(start_byte, 0xC0) == 0x80 then return end
            if offset + depth < n then
                local next_byte = text:byte(offset + depth + 1)
                if bit.band(next_byte, 0xC0) == 0x80 then return end
            end
            local piece_end = offset + depth
            while piece_end > offset and text:byte(piece_end) == 0 do piece_end = piece_end - 1 end
            if piece_end <= offset then return end
            local piece = text:sub(offset + 1, piece_end)
            if piece:find("\0", 1, true) ~= nil then return end
            local chars = core.decode_codepoints(piece, "SentencePiece training piece", false)
            if #chars <= 1 or #chars > cfg.max_sentencepiece_length then return end
            local ok, valid = pcall(core.is_valid_piece, cfg, piece)
            if not ok or not valid then return end
            if frequency[piece] == nil then
                frequency[piece] = freq
                frequency_count = frequency_count + 1
            else
                frequency[piece] = frequency[piece] + freq
            end
        end
        local stack = { { l = 0, depth = 0 } }
        for i = 1, n do
            local lcp_val = (i < n) and lcp[i] or 0
            local last_l = i - 1
            while lcp_val < stack[#stack].depth do
                local top = table.remove(stack)
                last_l = top.l
                local l, r, depth = top.l, i - 1, top.depth
                add_candidate(sa[l + 1], depth, r - l + 1)
                if lcp_val > stack[#stack].depth then
                    stack[#stack + 1] = { l = top.l, depth = lcp_val }
                end
            end
            if lcp_val > stack[#stack].depth then
                stack[#stack + 1] = { l = last_l, depth = lcp_val }
            end
        end
    end
    local function maybe_gc()
        local keep_limit = 8 * effective_seed_size
        if effective_seed_size <= 0 or frequency_count <= 2 * keep_limit then return end
        local entries = {}
        for piece, freq in pairs(frequency) do
            local chars = core.decode_codepoints(piece, "SentencePiece training piece", false)
            local score = f32(f32(freq) * #chars)
            entries[#entries + 1] = { piece = piece, freq = freq, score = score }
        end
        table.sort(entries, function(left, right)
            if left.score ~= right.score then return left.score > right.score end
            if #left.piece ~= #right.piece then return #left.piece > #right.piece end
            return left.piece < right.piece
        end)
        local kept = math.min(#entries, keep_limit)
        local next_frequency = {}
        for index = 1, kept do
            next_frequency[entries[index].piece] = entries[index].freq
        end
        frequency = next_frequency
        frequency_count = kept
    end
    local sentence_index = 1
    while sentence_index <= #context.sentences do
        local chunk = {}
        local bytes = 0
        while sentence_index <= #context.sentences and bytes < chunk_limit do
            local sentence = context.sentences[sentence_index]
            sentence_index = sentence_index + 1
            for _ = 1, sentence.weight do
                if bytes >= chunk_limit then break end
                chunk[#chunk + 1] = sentence.text
                chunk[#chunk + 1] = "\0"
                bytes = bytes + #sentence.text + 1
            end
        end
        local text = table.concat(chunk)
        if #text > 0 then process_chunk(text) end
        maybe_gc()
    end
    local candidates = {}
    for piece, freq in pairs(frequency) do
        if freq >= 2 then
            local chars = core.decode_codepoints(piece, "SentencePiece training piece", false)
            local score = f32(f32(freq) * #chars)
            candidates[#candidates + 1] = { piece = piece, score = score, freq = freq }
        end
    end
    table.sort(candidates, function(left, right)
        if left.score ~= right.score then return left.score > right.score end
        if #left.piece ~= #right.piece then return #left.piece > #right.piece end
        return left.piece < right.piece
    end)
    local kept = {}
    for index = 1, math.min(#candidates, effective_seed_size) do
        kept[#kept + 1] = { piece = candidates[index].piece, score = candidates[index].score }
    end
    return kept
end

local function load_seed_file(cfg, all_chars, seed)
    local path = cfg.seed_sentencepieces_file
    local file, message = io.open(path, "rb")
    assert(file ~= nil, "could not read SentencePiece seed_sentencepieces_file: " .. path
        .. (message and (" (" .. message .. ")") or ""))
    local seen = {}
    for piece in pairs(all_chars) do seen[piece] = true end
    local line_number = 0
    for line in file:lines() do
        line_number = line_number + 1
        if line:sub(-1) == "\r" then line = line:sub(1, -2) end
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
        assert(#fields >= 2,
            ("SentencePiece seed_sentencepieces_file line %d must be piece<TAB>freq"):format(line_number))
        local piece, freq_text = fields[1], fields[2]
        assert(freq_text:match("^%d+$") ~= nil
            and tonumber(freq_text) ~= nil and tonumber(freq_text) >= 1,
            ("SentencePiece seed_sentencepieces_file line %d could not parse frequency"):format(line_number))
        local frequency = tonumber(freq_text)
        local ok, chars = pcall(core.decode_codepoints, piece, "SentencePiece seed piece", false)
        local valid = ok and #chars > 0 and core.is_valid_piece(cfg, piece)
        if valid and not seen[piece] then
            seen[piece] = true
            if #seed >= cfg.seed_sentencepiece_size then
                break
            end
            seed[#seed + 1] = { piece = piece, score = f32(f32(frequency) * #chars) }
        end
    end
    file:close()
    table.sort(seed, function(left, right)
        if left.score ~= right.score then return left.score > right.score end
        return left.piece < right.piece
    end)
end

local function make_seed_pieces(context)
    local cfg = context.cfg
    local all_chars = {}
    for _, sentence in ipairs(context.sentences) do
        for _, entry in ipairs(core.decode_codepoints(sentence.text, "SentencePiece training text", false)) do
            if entry.codepoint ~= core.K_UNK_CP and entry.codepoint ~= core.K_BOUNDARY_CP then
                all_chars[entry.char] = (all_chars[entry.char] or 0) + sentence.weight
            end
        end
    end
    local seed = {}
    for _, item in ipairs(sorted_by_value(all_chars)) do
        seed[#seed + 1] = { piece = item.key, score = f32(item.value) }
    end
    if cfg.seed_sentencepieces_file ~= "" then
        load_seed_file(cfg, all_chars, seed)
    else
        local effective_seed_size = cfg.seed_sentencepiece_size
        if effective_seed_size == 0 then
            effective_seed_size = math.max(100000, cfg.vocab_size * 8)
        end
        for _, item in ipairs(extract_seed_candidates(context, effective_seed_size)) do
            seed[#seed + 1] = item
        end
    end
    return to_log_prob(seed)
end

local function set_model(pieces)
    assert(#pieces > 0, "SentencePiece unigram training produced no pieces")
    return { pieces = lattice_lib.build_model(pieces) }
end

local function run_e_step(model, sentences, thread_count)
    local workers = {}
    local piece_count = #model.pieces.pieces
    for worker = 1, thread_count do
        local expected = {}
        for index = 1, piece_count do expected[index] = 0.0 end
        local sentence_index = worker
        while sentence_index <= #sentences do
            local sentence = sentences[sentence_index]
            local lattice = lattice_lib.populate_nodes(model.pieces, sentence.text)
            local z = lattice_lib.populate_marginal(lattice, sentence.weight, expected)
            assert(z == z, "SentencePiece unigram likelihood is NaN")
            sentence_index = sentence_index + thread_count
        end
        workers[worker] = expected
    end
    local expected = workers[1]
    for worker = 2, thread_count do
        local other = workers[worker]
        for index = 1, piece_count do
            expected[index] = f32(expected[index] + other[index])
        end
    end
    return expected
end

local function run_m_step(model, expected)
    local new_pieces = {}
    local sum = 0.0
    for index = 1, #expected do
        local freq = expected[index]
        if freq >= 0.5 then
            new_pieces[#new_pieces + 1] = { piece = model.pieces.pieces[index], score = freq }
            sum = f32(sum + freq)
        end
    end
    local logsum = f32(digamma(sum))
    for _, entry in ipairs(new_pieces) do
        entry.score = f32(digamma(entry.score) - logsum)
    end
    return new_pieces
end

local function prune_sentence_pieces(model, sentences, desired_vocab_size, cfg)
    local pieces = model.pieces.pieces
    local scores = model.pieces.scores
    local count = #pieces
    local always_keep, alternatives = {}, {}
    for index = 1, count do
        always_keep[index] = true
        alternatives[index] = {}
        local lattice = lattice_lib.populate_nodes(model.pieces, pieces[index])
        local nbests = lattice_lib.nbest(lattice, 2)
        if #nbests <= 1 then
            always_keep[index] = true
        elseif #nbests[1].path >= 2 then
            always_keep[index] = false
        elseif #nbests[1].path == 1 then
            always_keep[index] = true
            for _, node in ipairs(nbests[2].path) do alternatives[index][#alternatives[index] + 1] = node.id end
        end
    end
    local workers = {}
    for worker = 1, cfg.num_threads do
        local worker_freq = {}
        for index = 1, count do worker_freq[index] = 0.0 end
        local sentence_index = worker
        while sentence_index <= #sentences do
            local sentence = sentences[sentence_index]
            local lattice = lattice_lib.populate_nodes(model.pieces, sentence.text)
            local path = lattice_lib.viterbi(lattice)
            for _, node in ipairs(path) do
                if node.id >= 0 then
                    local index = node.id + 1
                    worker_freq[index] = f32(worker_freq[index] + sentence.weight)
                end
            end
            sentence_index = sentence_index + cfg.num_threads
        end
        workers[worker] = worker_freq
    end
    local freq = workers[1]
    for worker = 2, cfg.num_threads do
        for index = 1, count do
            freq[index] = f32(freq[index] + workers[worker][index])
        end
    end
    local sum_double = 0.0
    for index = 1, count do sum_double = sum_double + freq[index] end
    local sum = f32(sum_double)
    local logsum = f32(math.log(sum))
    local candidates = {}
    local new_pieces = {}
    for index = 1, count do
        if freq[index] == 0 or not always_keep[index] then
            -- drop silently
        elseif #alternatives[index] == 0 then
            new_pieces[#new_pieces + 1] = { piece = pieces[index], score = scores[index] }
        else
            local logprob_sp = f32(math.log(freq[index]) - logsum)
            local factor = #alternatives[index] - 1
            local alt_total = f32(sum + f32(freq[index] * factor))
            local logsum_alt = f32(math.log(alt_total))
            local logprob_alt = 0.0
            for _, alt in ipairs(alternatives[index]) do
                local combined = f32(freq[alt + 1] + freq[index])
                local term = math.log(combined) - logsum_alt
                logprob_alt = f32(logprob_alt + term)
            end
            local weight = f32(freq[index] / sum)
            local loss = f32(weight * (logprob_sp - logprob_alt))
            candidates[#candidates + 1] = { index = index, loss = loss }
        end
    end
    table.sort(candidates, function(left, right)
        if left.loss ~= right.loss then return left.loss > right.loss end
        return left.index < right.index
    end)
    local pruned_size = math.max(desired_vocab_size, math.floor(f32(cfg.shrinking_factor * count)))
    for _, candidate in ipairs(candidates) do
        if #new_pieces == pruned_size then break end
        local index = candidate.index
        new_pieces[#new_pieces + 1] = { piece = pieces[index], score = scores[index] }
    end
    return new_pieces
end

local function prune_unreachable(model)
    local pieces = model.pieces.pieces
    local scores = model.pieces.scores
    local new_pieces = {}
    for index = 1, #pieces do
        local lattice = lattice_lib.populate_nodes(model.pieces, pieces[index])
        local self_node = nil
        for _, node in ipairs(lattice.begin_nodes[0] or {}) do
            if node.id == index - 1 and node.length == lattice.length then
                self_node = node
                break
            end
        end
        if self_node ~= nil then
            local original_score = self_node.score
            self_node.score = -math.huge
            local path, alternative_score = lattice_lib.viterbi(lattice)
            self_node.score = original_score
            if not (#path > 0 and alternative_score > original_score) then
                new_pieces[#new_pieces + 1] = { piece = pieces[index], score = scores[index] }
            end
        end
    end
    return new_pieces
end

local function sparse_pruning(model, sentences, desired_vocab_size, cfg)
    local target_size = desired_vocab_size
    local lambda = 0.0
    local epoch = 0
    while true do
        local expected = run_e_step(model, sentences, cfg.num_threads)
        if #expected > target_size * 1.05 then
            local desired_active = math.max(target_size, math.floor(#expected * 0.75))
            local active_counts = {}
            for index = 1, #expected do active_counts[index] = expected[index] end
            table.sort(active_counts, function(left, right) return left > right end)
            lambda = f32(math.max(lambda, active_counts[desired_active + 1]))
        end
        local new_pieces = {}
        for index = 1, #expected do
            if expected[index] >= lambda then
                local difference = f32(expected[index] - lambda)
                local count = math.max(f32(1e-4), difference)
                new_pieces[#new_pieces + 1] = { piece = model.pieces.pieces[index], score = f32(count) }
            end
        end
        model = set_model(to_log_prob(new_pieces))
        if #expected <= target_size or epoch >= 50 then break end
        epoch = epoch + 1
    end
    local post_expected = run_e_step(model, sentences, cfg.num_threads)
    local refit = {}
    for index = 1, #post_expected do
        local count = math.max(f32(1e-4), post_expected[index])
        refit[#refit + 1] = { piece = model.pieces.pieces[index], score = f32(count) }
    end
    return set_model(to_log_prob(refit))
end

local function finalize_pieces(context, model)
    local cfg = context.cfg
    local piece_score = {}
    for index = 1, #model.pieces.pieces do
        piece_score[model.pieces.pieces[index]] = model.pieces.scores[index]
    end
    local final_map, final_count = {}, 0
    local min_score_penalty = 0.0
    for _, entry in ipairs(context.required_sorted) do
        local piece = entry.char
        if final_map[piece] == nil then
            if piece_score[piece] ~= nil then
                final_map[piece] = piece_score[piece]
            else
                final_map[piece] = f32(model.pieces.min_score + min_score_penalty)
                min_score_penalty = f32(min_score_penalty + f32(0.0001))
            end
            final_count = final_count + 1
        end
    end
    local vocab_size = cfg.vocab_size - context.meta_count
    if vocab_size <= 0 then return {} end
    local sorted_pieces = {}
    for index = 1, #model.pieces.pieces do
        sorted_pieces[#sorted_pieces + 1] = {
            piece = model.pieces.pieces[index], score = model.pieces.scores[index],
        }
    end
    table.sort(sorted_pieces, function(left, right)
        if left.score ~= right.score then return left.score > right.score end
        return left.piece < right.piece
    end)
    for _, entry in ipairs(sorted_pieces) do
        if final_map[entry.piece] == nil then
            if final_count == vocab_size then break end
            final_map[entry.piece] = entry.score
            final_count = final_count + 1
        end
    end
    local result = {}
    for piece, score in pairs(final_map) do result[#result + 1] = { piece = piece, score = score } end
    table.sort(result, function(left, right)
        if left.score ~= right.score then return left.score > right.score end
        return left.piece < right.piece
    end)
    return result
end

function unigram.train(context)
    local cfg = context.cfg
    if not cfg.auto_character_coverage then
        assert(#context.required_sorted > 0, "SentencePiece unigram training requires covered characters")
    end
    local seed = make_seed_pieces(context)
    assert(#seed > 0, "SentencePiece unigram training produced no seed pieces")
    local model = set_model(seed)
    local sentences = context.sentences
    if cfg.split_by_whitespace then sentences = core.split_sentences_by_whitespace(context) end
    local desired_vocab_size = math.floor(cfg.vocab_size * 1.1)
    if cfg.auto_character_coverage then
        model = sparse_pruning(model, sentences, desired_vocab_size, cfg)
    else
        local iterations = 0
        while true do
            iterations = iterations + 1
            assert(iterations < 10000, "SentencePiece unigram EM did not converge")
            for _ = 1, cfg.num_sub_iterations do
                local expected = run_e_step(model, sentences, cfg.num_threads)
                model = set_model(run_m_step(model, expected))
            end
            model = set_model(prune_sentence_pieces(model, sentences, desired_vocab_size, cfg))
            if #model.pieces.pieces <= desired_vocab_size then break end
        end
    end
    model = set_model(prune_unreachable(model))
    local final_pieces = finalize_pieces(context, model)
    return core.finalize(context, final_pieces)
end

unigram._extract_seed_candidates = extract_seed_candidates

return unigram
