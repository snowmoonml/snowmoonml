-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")

local analysis = {}

local function array(values) return setmetatable(values or {}, json.array) end
local function object(values) return setmetatable(values or {}, json.object) end

local function dense_array(value, label, allow_empty)
    assert(type(value) == "table", label .. " must be a dense array")
    local length = #value
    for key in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key <= length and key % 1 == 0,
            label .. " must be a dense array")
    end
    assert(allow_empty or length > 0, label .. " must be non-empty")
    return length
end

local function exact_integer(value, label, minimum)
    assert(type(value) == "number" and value == value and value < 2^53
        and value == math.floor(value) and value >= minimum,
        label .. " must be an exact integer >= " .. tostring(minimum))
    return value
end

local function finite(value, label)
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
        label .. " must be a finite number")
    return value
end

local function nonnegative(value, label)
    finite(value, label)
    assert(value >= 0, label .. " must be nonnegative")
    return value
end

local function summarize_scores(values)
    local sorted = {}
    for index = 1, #values do sorted[index] = values[index] end
    table.sort(sorted)
    local total, minimum, maximum = 0, sorted[1], sorted[1]
    for index = 1, #sorted do
        local value = sorted[index]
        total = total + value
        if value < minimum then minimum = value end
        if value > maximum then maximum = value end
    end
    local mean = total / #sorted
    local variance = 0
    for index = 1, #sorted do
        local delta = sorted[index] - mean
        variance = variance + delta * delta
    end
    return mean, math.sqrt(variance / #sorted), minimum, maximum, maximum - minimum
end

function analysis.diagnose(options)
    assert(type(options) == "table", "diagnose options must be a table")
    local allowed = { metric = true, observations = true, random_baseline = true,
        max_seed_spread = true, min_above_random = true, monotonicity_tolerance = true,
        ranking_tolerance = true }
    for key in pairs(options) do
        assert(allowed[key], "unknown diagnose option: " .. tostring(key))
    end
    assert(type(options.metric) == "string" and options.metric ~= "",
        "diagnose metric must be a nonempty string")
    local observation_count = dense_array(options.observations, "diagnose observations")
    finite(options.random_baseline, "diagnose random_baseline")
    assert(options.max_seed_spread ~= nil, "diagnose max_seed_spread is required")
    nonnegative(options.max_seed_spread, "diagnose max_seed_spread")
    local min_margin = options.min_above_random == nil and 0 or options.min_above_random
    finite(min_margin, "diagnose min_above_random")
    local monotonicity_tolerance = options.monotonicity_tolerance == nil and 0
        or options.monotonicity_tolerance
    nonnegative(monotonicity_tolerance, "diagnose monotonicity_tolerance")
    local ranking_tolerance = options.ranking_tolerance == nil and 0 or options.ranking_tolerance
    nonnegative(ranking_tolerance, "diagnose ranking_tolerance")

    local data, seen = {}, {}
    for index = 1, observation_count do
        local observation = options.observations[index]
        assert(type(observation) == "table", "diagnose observation must be a table")
        for key in pairs(observation) do
            assert(key == "approach" or key == "step" or key == "seed" or key == "score",
                "unknown diagnose observation field: " .. tostring(key))
        end
        assert(type(observation.approach) == "string" and observation.approach ~= "",
            "diagnose observation approach must be a nonempty string")
        local step = exact_integer(observation.step, "diagnose observation step", 0)
        local seed = exact_integer(observation.seed, "diagnose observation seed", 0)
        local score = finite(observation.score, "diagnose observation score")
        local duplicate_key = observation.approach .. "\t" .. step .. "\t" .. seed
        assert(not seen[duplicate_key],
            "duplicate diagnose observation for approach/step/seed: " .. duplicate_key)
        seen[duplicate_key] = true
        local approach_data = data[observation.approach]
        if approach_data == nil then
            approach_data = { steps = {}, step_values = {} }
            data[observation.approach] = approach_data
        end
        local bucket = approach_data.steps[step]
        if bucket == nil then
            bucket = {}
            approach_data.steps[step] = bucket
            approach_data.step_values[#approach_data.step_values + 1] = step
        end
        bucket[#bucket + 1] = score
    end
    local approach_names = {}
    for name in pairs(data) do approach_names[#approach_names + 1] = name end
    table.sort(approach_names)

    local approaches = {}
    local by_name = {}
    for _, name in ipairs(approach_names) do
        local approach_data = data[name]
        table.sort(approach_data.step_values)
        local steps, step_entries, bucket_by_step = {}, {}, {}
        for _, step in ipairs(approach_data.step_values) do
            local values = approach_data.steps[step]
            local mean, std, minimum, maximum, spread = summarize_scores(values)
            local entry = object({
                step = step,
                seeds = #values,
                mean = mean,
                std = std,
                min = minimum,
                max = maximum,
                spread = spread,
            })
            steps[#steps + 1] = entry
            bucket_by_step[step] = entry
        end
        local violations = {}
        for index = 2, #steps do
            local previous, current = steps[index - 1], steps[index]
            if current.mean < previous.mean - monotonicity_tolerance then
                violations[#violations + 1] = object({
                    approach = name,
                    from_step = previous.step,
                    to_step = current.step,
                    from_mean = previous.mean,
                    to_mean = current.mean,
                    drop = previous.mean - current.mean,
                })
            end
        end
        local approach_entry = object({
            approach = name,
            steps = array(steps),
            passed = #violations == 0,
            violations = array(violations),
        })
        approaches[#approaches + 1] = approach_entry
        by_name[name] = { steps = steps, by_step = bucket_by_step }
    end

    local noise_violations, observed_max_spread = {}, 0
    for _, approach in ipairs(approaches) do
        for _, step in ipairs(approach.steps) do
            if step.spread > observed_max_spread then observed_max_spread = step.spread end
            if step.spread > options.max_seed_spread then
                noise_violations[#noise_violations + 1] = object({
                    approach = approach.approach,
                    step = step.step,
                    spread = step.spread,
                })
            end
        end
    end
    local low_noise = object({
        passed = #noise_violations == 0,
        observed_max_spread = observed_max_spread,
        threshold = options.max_seed_spread,
        violations = array(noise_violations),
    })

    local random_entries, above_random_passed = {}, true
    for _, approach in ipairs(approaches) do
        local final = approach.steps[#approach.steps]
        local margin = final.mean - options.random_baseline
        local passed = margin > min_margin
        if not passed then above_random_passed = false end
        random_entries[#random_entries + 1] = object({
            approach = approach.approach,
            step = final.step,
            mean = final.mean,
            margin = margin,
            passed = passed,
        })
    end
    local above_random = object({
        passed = above_random_passed,
        random_baseline = options.random_baseline,
        min_above_random = min_margin,
        approaches = array(random_entries),
    })

    local pair_entries, ranking_passed = {}, true
    for first = 1, #approach_names do
        for second = first + 1, #approach_names do
            local first_name, second_name = approach_names[first], approach_names[second]
            local shared_steps = {}
            for _, step in ipairs(by_name[first_name].steps) do
                if by_name[second_name].by_step[step.step] ~= nil then
                    shared_steps[#shared_steps + 1] = step.step
                end
            end
            table.sort(shared_steps)
            local order, flips = {}, {}
            local initial_sign, initial_step = nil, nil
            for _, step in ipairs(shared_steps) do
                local a = by_name[first_name].by_step[step].mean
                local b = by_name[second_name].by_step[step].mean
                local difference = a - b
                local sign = math.abs(difference) <= ranking_tolerance and 0
                    or (difference > 0 and 1 or -1)
                if sign ~= 0 then
                    if initial_sign == nil then
                        initial_sign, initial_step = sign, step
                    elseif sign ~= initial_sign then
                        flips[#flips + 1] = object({
                            step = step,
                            initial_step = initial_step,
                            initial_sign = initial_sign,
                            sign = sign,
                            difference = difference,
                        })
                    end
                end
                order[#order + 1] = object({
                    step = step,
                    first_mean = a,
                    second_mean = b,
                    difference = difference,
                    sign = sign,
                })
            end
            local passed = #flips == 0
            if not passed then ranking_passed = false end
            pair_entries[#pair_entries + 1] = object({
                first = first_name,
                second = second_name,
                steps = array(order),
                passed = passed,
                violations = array(flips),
            })
        end
    end
    local ranking = object({
        passed = ranking_passed,
        pairs = array(pair_entries),
    })
    local monotonic_passed = true
    for _, approach in ipairs(approaches) do
        if not approach.passed then monotonic_passed = false end
    end
    local monotonicity = object({
        passed = monotonic_passed,
        approaches = array(approaches),
    })
    return object({
        schema = "snowmoon.eval.diagnose.v1",
        metric = options.metric,
        passed = monotonic_passed and low_noise.passed and above_random.passed and ranking_passed,
        observation_count = observation_count,
        criteria = object({
            monotonicity = monotonicity,
            low_noise = low_noise,
            above_random = above_random,
            ranking_consistency = ranking,
        }),
    })
end

local function validate_report(report, label)
    assert(type(report) == "table" and report.schema == "snowmoon.eval.v1",
        label .. " is not a snowmoon.eval.v1 report")
    assert(type(report.task) == "table", label .. " task metadata is missing")
    assert(type(report.split) == "string", label .. " split is missing")
    local count = dense_array(report.metrics, label .. " metrics")
    for index = 1, count do
        local entry = report.metrics[index]
        assert(type(entry) == "table" and type(entry.metric) == "string"
            and type(entry.mode) == "string", label .. " metric entry is malformed")
        finite(entry.value, label .. " metric value")
        exact_integer(entry.count, label .. " metric count", 1)
    end
    assert(report.provenance == nil or type(report.provenance) == "table",
        label .. " provenance must be a table")
    return count
end

local function metric_map(report, label)
    local map, order = {}, {}
    for _, entry in ipairs(report.metrics) do
        local key = entry.metric .. "\t" .. entry.mode
        assert(map[key] == nil, label .. " has duplicate metric/mode entry: " .. key)
        map[key] = entry
        order[#order + 1] = key
    end
    return map, order
end

function analysis.compare(reference, candidate, options)
    assert(options == nil or type(options) == "table", "compare options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "decay_progress_tolerance", "unknown compare option: " .. tostring(key))
    end
    local decay_tolerance = options.decay_progress_tolerance == nil and 1e-9
        or options.decay_progress_tolerance
    nonnegative(decay_tolerance, "compare decay_progress_tolerance")
    validate_report(reference, "reference")
    validate_report(candidate, "candidate")
    for _, field in ipairs({ "name", "formulation", "model_phase", "long_context",
        "exact_match_lowercase" }) do
        assert(reference.task[field] == candidate.task[field],
            "cannot compare eval reports with different task " .. field .. ": "
                .. tostring(reference.task[field]) .. " vs " .. tostring(candidate.task[field]))
    end
    assert(reference.split == candidate.split,
        "cannot compare eval reports with different split: "
            .. reference.split .. " vs " .. candidate.split)
    local reference_settings = reference.settings == nil and json.object() or reference.settings
    local candidate_settings = candidate.settings == nil and json.object() or candidate.settings
    assert(json.encode(reference_settings) == json.encode(candidate_settings),
        "cannot compare eval reports with different settings")

    local reference_provenance = reference.provenance or {}
    local candidate_provenance = candidate.provenance or {}
    if reference_provenance.decay_stage ~= nil or candidate_provenance.decay_stage ~= nil then
        assert(reference_provenance.decay_stage ~= nil and candidate_provenance.decay_stage ~= nil,
            "missing decay_stage provenance for checkpoint comparison")
        assert(reference_provenance.decay_stage == candidate_provenance.decay_stage,
            "cannot compare checkpoints at different decay stages: "
                .. tostring(reference_provenance.decay_stage) .. " vs "
                .. tostring(candidate_provenance.decay_stage))
    end
    if reference_provenance.decay_progress ~= nil or candidate_provenance.decay_progress ~= nil then
        assert(reference_provenance.decay_progress ~= nil and candidate_provenance.decay_progress ~= nil,
            "missing decay_progress provenance for checkpoint comparison")
        finite(reference_provenance.decay_progress, "reference decay_progress")
        finite(candidate_provenance.decay_progress, "candidate decay_progress")
        assert(math.abs(reference_provenance.decay_progress - candidate_provenance.decay_progress)
            <= decay_tolerance,
            ("cannot compare checkpoints at different decay progress: %.12g vs %.12g")
                :format(reference_provenance.decay_progress, candidate_provenance.decay_progress))
    end

    local reference_map, reference_order = metric_map(reference, "reference")
    local candidate_map = metric_map(candidate, "candidate")
    local entries = {}
    for _, key in ipairs(reference_order) do
        local current = candidate_map[key]
        local metric, mode = key:match("^(.-)\t(.*)$")
        assert(current ~= nil, ("eval report metric matrix mismatch: candidate missing metric %s mode %s")
            :format(metric, mode))
        assert(reference_map[key].count == current.count,
            ("cannot compare eval reports with different sample counts for %s/%s: %d vs %d")
                :format(metric, mode, reference_map[key].count, current.count))
        entries[#entries + 1] = object({
            metric = metric,
            mode = mode,
            reference = reference_map[key].value,
            candidate = current.value,
            delta = current.value - reference_map[key].value,
            count = current.count,
        })
    end
    for key in pairs(candidate_map) do
        assert(reference_map[key] ~= nil,
            ("eval report metric matrix mismatch: candidate has unexpected metric/mode %s")
                :format(key:gsub("\t", "/")))
    end

    local result = {
        schema = "snowmoon.eval.compare.v1",
        task = reference.task,
        split = reference.split,
        decay_equivalent = true,
        metric_count = #entries,
        entries = array(entries),
        reference_provenance = reference_provenance,
        candidate_provenance = candidate_provenance,
    }
    return object(result)
end

return analysis
