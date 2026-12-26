-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local perplexity = require("snowmoon.metrics.text.perplexity")
local bleu = require("snowmoon.metrics.text.bleu")
local rouge = require("snowmoon.metrics.text.rouge")
local errors = require("snowmoon.metrics.text.errors")
local chrf = require("snowmoon.metrics.text.chrf")

return {
    perplexity = perplexity.perplexity,
    bleu = bleu.bleu,
    rouge = rouge.rouge,
    chrf = chrf.chrf,
    exact_match = errors.exact_match,
    word_error_rate = errors.word_error_rate,
    character_error_rate = errors.character_error_rate,
}
