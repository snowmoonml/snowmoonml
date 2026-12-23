-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- SentencePiece v0.2.3 WORD and CHAR trainers. These deterministic frequency
-- learners mirror word_model_trainer.cc and char_model_trainer.cc.

local dtype = require("snowmoon.core.dtype")
local core = require("snowmoon.data.sentencepiece.trainer.core")

local simple = {}

local function log_probability(count, total)
    local value = dtype.scalar(math.log(dtype.scalar(count)))
        - dtype.scalar(math.log(dtype.scalar(total)))
    return dtype.scalar(value)
end

local function train_word(context)
    local cfg = context.cfg
    local frequencies = {}
    for _, sentence in ipairs(context.sentences) do
        for _, word in ipairs(core.split_into_words(sentence.text, false, false)) do
            frequencies[word] = (frequencies[word] or 0) + sentence.weight
        end
    end
    local vocab_size = cfg.vocab_size - context.meta_count
    assert(vocab_size >= 0,
        "SentencePiece training vocab_size is smaller than meta pieces")
    local total = 0
    for _, count in pairs(frequencies) do total = total + count end
    assert(total > 0, "SentencePiece training corpus has no words")
    local entries = {}
    for word, count in pairs(frequencies) do entries[#entries + 1] = { word = word, count = count } end
    table.sort(entries, function(left, right)
        if left.count ~= right.count then return left.count > right.count end
        return left.word < right.word
    end)
    local final_pieces = {}
    for _, entry in ipairs(entries) do
        if entry.word:find(core.K_UNK_SYMBOL, 1, true) == nil then
            if not cfg.use_all_vocab and #final_pieces == vocab_size then break end
            final_pieces[#final_pieces + 1] = {
                piece = entry.word, score = log_probability(entry.count, total),
            }
        end
    end
    return core.finalize(context, final_pieces)
end

local function train_char(context)
    local cfg = context.cfg
    local vocab_size = cfg.vocab_size - context.meta_count
    assert(vocab_size >= 0,
        "SentencePiece training vocab_size is smaller than meta pieces")
    local total = 0
    for _, entry in ipairs(context.required_sorted) do total = total + entry.count end
    assert(total > 0, "SentencePiece training corpus has no characters")
    local final_pieces = {}
    for _, entry in ipairs(context.required_sorted) do
        if not cfg.use_all_vocab and #final_pieces == vocab_size then break end
        final_pieces[#final_pieces + 1] = {
            piece = entry.char, score = log_probability(entry.count, total),
        }
    end
    return core.finalize(context, final_pieces)
end

function simple.train(context)
    if context.cfg.model_type == "word" then return train_word(context) end
    assert(context.cfg.model_type == "char", "unsupported simple SentencePiece model type")
    return train_char(context)
end

return simple
