-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local analysis = require("snowmoon.eval.analysis")
local dataset = require("snowmoon.eval.dataset")
local report = require("snowmoon.eval.report")
local scoring = require("snowmoon.eval.scoring")

return {
    task = dataset.task,
    decontaminate = dataset.decontaminate,
    normalize_text = dataset.normalize_text,
    word_ngrams = dataset.word_ngrams,
    evaluate = scoring.evaluate,
    diagnose = analysis.diagnose,
    compare = analysis.compare,
    report_json = report.encode,
    report_decode = report.decode,
}
