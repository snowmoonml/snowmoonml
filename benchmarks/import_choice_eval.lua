-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local report_io = require("snowmoon.eval.report")
local function import(path, case, runtime)
    local file = assert(io.open(path, "r"))
    local report = report_io.decode(assert(file:read("*a")))
    assert(file:close())
    assert(report.task.formulation == "cf" or report.task.formulation == "mcf", "expected a choice-scoring eval report")
    assert(type(report.runs) == "table" and #report.runs == 1 and report.runs[1].label == "deterministic",
        "expected one deterministic choice-scoring run")
    local items = report.runs[1].items
    assert(type(items) == "table" and #items > 0, "eval report is missing per-item scores")
    local inputs = setmetatable({ task = report.task.name, formulation = report.task.formulation,
        split = report.split, split_fingerprint = report.split_fingerprint, normalization = report.settings.normalization,
        encoded_input_identity = report.settings.encoded_input_identity }, json.object)
    for _, name in ipairs({ "task", "formulation", "split", "split_fingerprint", "normalization", "encoded_input_identity" }) do
        local value = inputs[name]
        assert(type(value) == "string" and value:match("%S"), "invalid eval input " .. name)
    end

    local units = { accuracy = "1", accuracy_raw = "1", choice_log_loss = "nat",
        mean_gold_logprob = "nat" }
    local metrics = setmetatable({}, json.object)
    for _, row in ipairs(report.metrics) do
        if row.mode == "all" and units[row.metric] then
            assert(not metrics[row.metric] and row.count == #items, "duplicate metric or mismatched item count")
            metrics[row.metric] = setmetatable({ value = row.value, unit = units[row.metric], scope = "choice_eval_all",
                aggregation = "mean", population = "items", samples = row.count }, json.object)
        end
    end
    return setmetatable({ schema = "snowmoon.benchmark.result.v1", case = case, runtime = runtime,
        source = path, inputs = inputs, metrics = metrics }, json.object)
end

if ... == "benchmarks.import_choice_eval" then return import end

assert(#arg == 3, "expected EVAL_REPORT.json CASE RUNTIME")
print(json.encode(import(unpack(arg))))
