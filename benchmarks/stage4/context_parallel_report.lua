-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Compare runs made with the same device, rank count, model, and update budget.
local json = require("snowmoon.core.json")
local results = require("benchmarks.stage4.context_parallel_results")
assert(#arg == 1 or #arg == 3, "usage: context_parallel_report.lua LOG [EXPECTED_CONTEXTS EXPECTED_RANKS]")
local rows = results.analyze(arg[1], { contexts = arg[2], ranks = arg[3] })
for _, row in ipairs(rows) do print(json.encode(row)) end
