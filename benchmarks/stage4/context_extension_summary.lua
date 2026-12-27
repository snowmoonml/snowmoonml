-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Usage: luajit benchmarks/stage4/context_extension_summary.lua REPORT_JSONL
local json = require("snowmoon.core.json")
local summary = require("benchmarks.stage4.context_extension_summary_lib")
assert(#arg == 1, "expected context-extension report JSONL")
local rows = {}
for line in io.lines(arg[1]) do
    assert(line ~= "", "empty context-extension summary row")
    local ok, row = pcall(json.decode, line)
    assert(ok and type(row) == "table", "invalid context-extension summary JSON")
    rows[#rows + 1] = row
end
for _, row in ipairs(summary.summarize(rows)) do print(json.encode(row)) end
