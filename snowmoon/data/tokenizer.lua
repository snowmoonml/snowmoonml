-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sentencepiece = require("snowmoon.data.sentencepiece")
local bpe = require("snowmoon.data.tokenizer.bpe")
local wordpiece = require("snowmoon.data.tokenizer.wordpiece")
local training = require("snowmoon.data.tokenizer.training")
local loaders = require("snowmoon.data.tokenizer.loaders")

local tokenizer = {
    BPE = bpe.BPE,
    train_bpe = training.train_bpe,
    WordPiece = wordpiece.WordPiece,
    train_wordpiece = training.train_wordpiece,
    load_bpe = loaders.load_bpe,
    load_wordpiece = loaders.load_wordpiece,
    from_pretrained = loaders.from_pretrained,
    load_sentencepiece = function(path, options) return sentencepiece.load(path, options) end,
    SentencePiece = function(state) return sentencepiece.from_state(state) end,
    train_sentencepiece = function(texts, options) return sentencepiece.train(texts, options) end,
}

return tokenizer
