-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.chrf")

local function near(actual, expected, label, tolerance)
    assert(math.abs(actual - expected) <= (tolerance or 1e-4),
        ("%s expected %.10g, got %.10g"):format(label, expected, actual))
end

for index, case in ipairs(fixture.eps_cases) do
    local metric = sm.metrics.chrf({ beta = 3, eps_smoothing = true })
    metric:update(case.hypotheses, case.references)
    near(metric:compute(), case.expected, "chrf eps " .. index)
end
for index, case in ipairs(fixture.effective_cases) do
    local metric = sm.metrics.chrf({ beta = 3, eps_smoothing = false })
    metric:update(case.hypotheses, case.references)
    near(metric:compute(), case.expected, "chrf effective " .. index)
end
for index, case in ipairs(fixture.whitespace_cases) do
    local metric = sm.metrics.chrf({ beta = 3, whitespace = true })
    metric:update(case.hypotheses, case.references)
    near(metric:compute(), case.expected, "chrf whitespace " .. index)
end
for index, case in ipairs(fixture.sentence_cases) do
    local metric = sm.metrics.chrf({ eps_smoothing = true })
    metric:update({ case.hypothesis }, case.references)
    near(metric:compute(), case.expected, "chrf sentence " .. index)
end
local multi = sm.metrics.chrf({ beta = 3 })
multi:update({ "risk assessment" }, { { "unrelated reference", "risk assessment" } })
assert(multi:compute() == 100)
local lowercase = sm.metrics.chrf({ lowercase = true })
lowercase:update({ "ABC" }, { "abc" })
assert(lowercase:compute() == 100)
local word = sm.metrics.chrf({ char_order = 1, word_order = 1 })
word:update({ "hello, world!" }, { "hello , world !" })
assert(word:compute() == 100)
local streamed = sm.metrics.chrf({ beta = 3, eps_smoothing = true })
streamed:update({ "abcdefg" }, { "hijklmnop" })
streamed:update({ "a" }, { "a" })
local combined = sm.metrics.chrf({ beta = 3, eps_smoothing = true })
combined:update({ "abcdefg", "a" }, { "hijklmnop", "a" })
near(streamed:compute(), combined:compute(), "chrf streaming")
assert(streamed:reset():compute() == 0)
local rollback = sm.metrics.chrf()
rollback:update({ "the cat" }, { "the cat" })
local before = rollback:compute()
check.fails("references length must match hypotheses", function()
    rollback:update({ "a", "b" }, { "a" })
end)
assert(rollback:compute() == before)
check.fails("unknown metric option: typo", function() sm.metrics.chrf({ typo = true }) end)
check.fails("char_order must be a positive exact integer", function() sm.metrics.chrf({ char_order = 0 }) end)
check.fails("word_order must be a non-negative exact integer", function() sm.metrics.chrf({ word_order = -1 }) end)
check.fails("beta must be positive and finite", function() sm.metrics.chrf({ beta = 0 }) end)
check.fails("eps_smoothing must be a boolean", function() sm.metrics.chrf({ eps_smoothing = 1 }) end)
check.fails("chrf update expects at least one hypothesis", function() sm.metrics.chrf():update({}, {}) end)
check.fails("chrf hypotheses must be strings", function() sm.metrics.chrf():update({ 1 }, { "a" }) end)
check.fails("chrf reference entry must contain at least one reference", function()
    sm.metrics.chrf():update({ "a" }, { {} })
end)
assert(sm.metrics.chrf_score == sm.metrics.chrf)
print("PASS chrF/chrF++ SacreBLEU fixtures, options, multiple references, streaming, rollback, and validation")
