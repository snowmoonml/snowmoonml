-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local files = require("snowmoon.core.checkpoint_file")
local results = {}
local modes = { "ring/contiguous", "ring/zigzag", "all_gather/contiguous", "all_gather/zigzag" }
local qualification = {
    contexts = "1024,2048", ranks = 2, warmup = 3, updates = 15,
    hidden = 16, layers = 2, heads = 2,
}
local allowed = {}
for _, mode in ipairs(modes) do allowed[mode] = true end

local function number(value, name, minimum, integral)
    local result = tonumber(value)
    assert(result and result >= minimum and result < math.huge
        and (not integral or (result < 2^53 and result % 1 == 0)),
        "invalid context parallel " .. name)
    return result
end

local function list(text, name, minimum, integral)
    assert(text and not text:match("^,") and not text:match(",$") and not text:find(",,", 1, true),
        "invalid context parallel " .. name)
    local result = {}
    for value in text:gmatch("[^,]+") do result[#result + 1] = number(value, name, minimum, integral) end
    assert(#result > 0, "empty context parallel " .. name)
    return result
end

local function median(values)
    local sorted = {}
    for index, value in ipairs(values) do sorted[index] = value end
    table.sort(sorted)
    return sorted[math.floor((#sorted + 1) / 2)]
end

local function check_score_budget(fields, options, length, local_time)
    if not options.heads then return end
    local scale = 4 * options.heads
    local dense = scale * local_time * length
    local expected = dense
    if fields.mode == "ring" then
        expected = scale * local_time * local_time
    elseif fields.partition == "zigzag" then
        expected = scale * length * length
    end
    assert(number(fields.local_score_bytes, "local score bytes", 1, true) == expected
        and number(fields.dense_cp_score_bytes, "dense score bytes", 1, true) == dense,
        "context parallel score budget differs from the workload")
end

local function parse_fields(content)
    local fields = {}
    for token in content:gmatch("%S+") do
        local key, value = token:match("^([%w_]+)=(%S+)$")
        assert(key and not fields[key], "invalid or repeated context parallel field: " .. token)
        fields[key] = value
    end
    return fields
end

local function rank_record(line)
    local content = line:match("^STAGE4 context_parallel ([^\r\n]*)")
    if content then assert(content:find("%S"), "empty context parallel rank record") end
    return content
end

function results.analyze(path, options)
    options = options or {}
    local expected, expected_ranks = nil, nil
    if options.contexts then
        expected = list(options.contexts, "expected context lengths", 1, true)
        expected_ranks = number(options.ranks, "expected rank count", 1, true)
        table.sort(expected)
        for index = 2, #expected do
            assert(expected[index] ~= expected[index - 1], "repeated expected context length")
        end
    end

    local contexts, order, suite_design = {}, {}, nil
    files.with_file(path, "rb", function(file)
        for line in file:lines() do
            local content = rank_record(line)
            if content then
                local fields = parse_fields(content)
                local rank, ranks
                if fields.rank then rank, ranks = fields.rank:match("^(%d+)/(%d+)$") end
                rank, ranks = number(rank, "rank", 0, true), number(ranks, "rank count", 1, true)
                local length = number(fields.context, "context", 1, true)
                local local_time = number(fields.local_time, "local time", 1, true)
                local warmup = number(fields.warmup_updates, "warmup updates", 1, true)
                local updates = number(fields.measured_updates, "measured updates", 3, true)
                local hidden = number(fields.hidden, "hidden size", 1, true)
                local layers = number(fields.layers, "layers", 1, true)
                assert(rank < ranks and length == local_time * ranks, "inconsistent context parallel layout")
                assert(not expected_ranks or ranks == expected_ranks, "unexpected context parallel rank count")
                local name = assert(fields.mode) .. "/" .. assert(fields.partition)
                assert(allowed[name], "unknown context parallel mode or partition")
                assert(fields.partition ~= "zigzag" or local_time % 2 == 0, "zigzag context parallel local time must be even")
                if options.warmup then
                    assert(warmup == options.warmup and updates == options.updates,
                        "context parallel qualification update budget differs")
                    assert(hidden == options.hidden and layers == options.layers,
                        "context parallel qualification model shape differs")
                end
                check_score_budget(fields, options, length, local_time)
                local has_samples = fields.step_samples_ms ~= nil or fields.wait_samples_ms ~= nil
                assert(not expected or has_samples, "missing per-update context parallel samples")
                local design = table.concat({ ranks, warmup, updates, hidden, layers, tostring(has_samples) }, "/")
                suite_design = suite_design or design
                assert(design == suite_design, "context parallel sweep mixes rank counts, model shapes, or update budgets")
                local context = contexts[length]
                if not context then
                    context = { ranks = ranks, updates = updates, warmup = warmup, modes = {}, has_samples = has_samples }
                    contexts[length] = context
                    order[#order + 1] = length
                end
                local mode = context.modes[name] or { ranks = {}, loss = 0, step = 0, wait = 0, peak = 0, slowest = {} }
                context.modes[name] = mode
                assert(not mode.ranks[rank + 1], "duplicate context parallel rank")
                local step = number(fields.step_ms, "step duration", 0, false)
                local wait = number(fields.collective_wait_ms, "collective wait duration", 0, false)
                local peak = number(fields.cuda_peak_reserved, "peak reservation", 0, true)
                local allocated = number(fields.cuda_peak_allocated, "peak allocation", 0, true)
                local calls = number(fields.collective_wait_calls, "collective wait calls", 1, true)
                local initial_reserved = number(fields.cuda_reserved_before, "initial reservation", 0, true)
                local initial_allocated = number(fields.cuda_allocated_before, "initial allocation", 0, true)
                assert(step > 0 and wait <= step and calls >= updates and initial_reserved >= initial_allocated
                    and peak >= initial_reserved and peak >= allocated and allocated >= initial_allocated,
                    "inconsistent context parallel timing or memory")
                local measurement = { rank = rank, step_ms = step, collective_wait_ms = wait,
                    collective_wait_calls = calls, peak_allocated_bytes = allocated, peak_reserved_bytes = peak }
                if has_samples then
                    local steps = list(fields.step_samples_ms, "step samples", 0.001)
                    local waits = list(fields.wait_samples_ms, "wait samples", 0)
                    assert(#steps == updates and #waits == updates and median(steps) == step and median(waits) == wait,
                        "context parallel sample counts or medians differ")
                    for index = 1, updates do
                        assert(waits[index] <= steps[index], "collective wait exceeds its update duration")
                        mode.slowest[index] = math.max(mode.slowest[index] or 0, steps[index])
                    end
                    measurement.step_samples_ms, measurement.wait_samples_ms = steps, waits
                end
                mode.ranks[rank + 1] = measurement
                mode.loss = mode.loss + number(fields.loss, "loss", 0, false)
                mode.step, mode.wait, mode.peak = math.max(mode.step, step), math.max(mode.wait, wait), math.max(mode.peak, peak)
            end
        end
    end)
    assert(#order > 0, "missing context parallel measurements")
    table.sort(order)
    if expected then
        assert(#order == #expected, "context parallel sweep is missing or has extra lengths")
        for index, length in ipairs(order) do
            assert(length == expected[index], "unexpected context parallel length")
        end
    end
    local output = {}
    for _, length in ipairs(order) do
        local context = contexts[length]
        local reference
        for _, name in ipairs(modes) do
            local mode = assert(context.modes[name], "missing context parallel mode " .. name)
            for rank = 1, context.ranks do assert(mode.ranks[rank], "missing rank in " .. name) end
            local loss = mode.loss / context.ranks
            reference = reference or loss
            assert(math.abs(loss - reference) <= 1e-5, "context parallel loss parity failure for " .. name)
            output[#output + 1] = {
                context = length, mode = name, ranks = context.ranks, measured_updates = context.updates,
                warmup_updates = context.warmup, slowest_rank_step_ms = mode.step,
                median_of_slowest_update_ms = context.has_samples and median(mode.slowest) or nil,
                max_rank_collective_wait_ms = mode.wait, max_rank_reserved_bytes = mode.peak, mean_rank_loss = loss,
                rank_measurements = mode.ranks,
            }
        end
    end
    return output
end

function results.verify_qualification(rank_log, report, checked)
    local rows = results.analyze(rank_log, qualification)
    local pending = {}
    for _, row in ipairs(rows) do pending[row.context .. "/" .. row.mode] = json.encode(row) end
    files.with_file(report, "rb", function(file)
        for line in file:lines() do
            local row = json.decode(line)
            assert(getmetatable(row) == json.object and type(row.context) == "number" and type(row.mode) == "string",
                "invalid context parallel qualification row")
            local key = row.context .. "/" .. row.mode
            assert(pending[key], "unexpected or repeated context parallel qualification row: " .. key)
            assert(json.encode(row) == pending[key], "context parallel qualification report differs from raw ranks: " .. key)
            pending[key] = nil
        end
    end)
    assert(next(pending) == nil, "incomplete context parallel qualification report")
    files.with_file(rank_log, "rb", function(combined)
        local expected_records = #rows * qualification.ranks / #modes
        for _, name in ipairs(modes) do
            local relative = "context-parallel/" .. name:gsub("/", "-") .. ".log"
            local source = assert(checked[relative], "missing checksummed context parallel mode log: " .. relative)
            files.with_file(source, "rb", function(mode_log)
                local count = 0
                while true do
                    local line = mode_log:read("*L")
                    if not line then break end
                    assert(combined:read(#line) == line, "combined context parallel rank log differs from " .. relative)
                    local content = rank_record(line)
                    if content then
                        local fields = parse_fields(content)
                        assert(fields.mode .. "/" .. fields.partition == name,
                            "context parallel mode log contains a different workload: " .. relative)
                        count = count + 1
                    end
                end
                assert(count == expected_records, "incomplete context parallel mode log: " .. relative)
            end)
        end
        assert(not combined:read(1), "combined context parallel rank log contains extra data")
    end)
end

return results
