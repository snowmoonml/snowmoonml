-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local split = require("snowmoon.metrics.text.sentence_split")
local function equal(actual, expected, label)
    assert(#actual == #expected, label .. ": wrong sentence count " .. #actual)
    for index = 1, #expected do assert(actual[index] == expected[index], label .. ": sentence " .. index) end
end
equal(split.split("Dr. Smith went home. He slept!", true), { "Dr. Smith went home.", "He slept!" }, "abbreviation")
equal(split.split("J. K. Rowling wrote books. She spoke.", true),
    { "J. K. Rowling wrote books.", "She spoke." }, "initials")
equal(split.split("Ph.D. students worked. They finished.", true),
    { "Ph.D. students worked.", "They finished." }, "dotted acronym")
equal(split.split("The value is 3.14 today. Next value.", true),
    { "The value is 3.14 today.", "Next value." }, "decimal")
equal(split.split("Wait... Then go.", true), { "Wait...", "Then go." }, "capitalized ellipsis")
equal(split.split("Wait... what happened?", true), { "Wait... what happened?" }, "lowercase ellipsis")
equal(split.split("First line\nsecond line", false), { "First line", "second line" }, "line mode")
print("PASS sentence split abbreviations, initials, dotted acronyms, decimals, ellipsis, and line mode")
