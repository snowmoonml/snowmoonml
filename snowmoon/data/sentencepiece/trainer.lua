-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local core = require("snowmoon.data.sentencepiece.trainer.core")
local bpe = require("snowmoon.data.sentencepiece.trainer.bpe")
local simple = require("snowmoon.data.sentencepiece.trainer.simple")
local unigram = require("snowmoon.data.sentencepiece.trainer.unigram")

local trainer = {}

function trainer.train(texts, options)
    local cfg = core.validate_options(options)
    local context = core.prepare(texts, cfg)
    if cfg.model_type == "bpe" then return bpe.train(context) end
    if cfg.model_type == "unigram" then return unigram.train(context) end
    return simple.train(context)
end

return trainer
