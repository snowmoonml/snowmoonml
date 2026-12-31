-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local metric_specs = require("benchmarks.inference.contract_metrics")
local path, case, runtime, context = unpack(arg)
context = tonumber(context)
assert(#arg == 4 and context and context > 0 and context % 1 == 0,
    "expected MATCHED_RESULTS.json CASE RUNTIME PROMPT_TOKENS")

local file = assert(io.open(path, "r"))
local rows = json.decode(assert(file:read("*a")))
assert(file:close())
assert(getmetatable(rows) == json.array, "expected a matched inference results array")
local match
for _, row in ipairs(rows) do
    if row.runtime == runtime and row.context == context then
        assert(not match, "duplicate runtime and context in matched results")
        match = row
    end
end
assert(match, "runtime and context not found in matched results")
local trials = match.trials
assert(getmetatable(trials) == json.array and #trials > 0, "missing raw trials")
local generated = trials[1].generated
assert(type(generated) == "number" and generated >= 2 and generated < 2 ^ 53 and generated % 1 == 0,
    "invalid generated token count")

print(json.encode({
    schema = "snowmoon.benchmark.result.v1", case = case, runtime = runtime, source = path,
    inputs = { prompt_tokens = context, generated_tokens = generated },
    metrics = metric_specs.summarize(trials, context, generated),
}))
