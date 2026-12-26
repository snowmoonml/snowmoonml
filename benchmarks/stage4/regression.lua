-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Stage 4 correctness/timing regression checker.
-- Usage:
--   luajit benchmarks/stage4/regression.lua check ACCEPTED.log CANDIDATE.log ALLOWANCE
--   luajit benchmarks/stage4/regression.lua accept CANDIDATE.log NEW_ACCEPTED.log --confirm-accepted-change

local function die(message) error(message, 0) end

local FIXED_TOLERANCE_BOUND = 1e-3
local identity_fields = {
    config = true, device = true, precision = true, model = true, revision = true,
    tokens = true, steps = true, epochs = true, batch = true, batch_size = true,
    rows = true, packed_rows = true, packed_batch = true, unpacked_batch = true,
    context = true, window = true, length = true, sink_tokens = true, stages = true,
    active_targets = true, unpacked_active_targets = true, packed_active_targets = true,
    sequence = true, prefill = true, capacity = true, rank = true, world_size = true,
    split = true, splits = true, config_hash = true, dataset_identity = true,
    unpacked_updates = true, packed_updates = true, fresh_process_workers = true,
}
local identity_strings = {
    config = true, device = true, precision = true, model = true, revision = true,
    cache_semantics = true, mfu_denominator_kernel = true, mfu_denominator_theoretical = true,
    copy_probe = true, tiny_probe = true, matmul_probe = true, pcie_probe = true,
    health_status = true,
}
local required_errors = {
    llama_result = { "checkpoint_parameter_error", "checkpoint_logits_error", "cached_max_error", "decode_max_error" },
    long_context_result = { "reference_logits_error", "reference_loss_error", "cached_prefix_error" },
    eval_harness_result = { "reference_error" },
    infrastructure_result = { "graph_parity_error" },
    sft_contracts_result = { "chat_mask_error", "schedule_resume_error" },
    pretrained_result = { "prompt_max_error", "cached_max_error", "padded_max_error",
        "padded_cached_max_error", "reference_max_error" },
    pretrained_finetune_result = { "loss_error", "gradient_max_error", "checkpoint_logit_error" },
    pretrained_long_result = { "prompt_max_error", "cached_max_error" },
    diagnostics_result = { "checkpoint_load_error", "resume_parameter_error", "resume_loss_error" },
    inference_result = { "parity_max_error", "reference_max_error", "reset_max_error",
        "masked_parity_error", "masked_prefix_error" },
    context_extension_result = { "resume_parameter_error", "resume_loss_error" },
    packed_lm_result = { "isolation_error" },
    attention_scope_result = { "compact_max_error" },
}
local resume_errors = { "parameter_max_error", "optimizer_max_error", "loss_error",
    "validation_error", "scale_error", "growth_tracker_error" }

local function required_error_fields(category)
    if required_errors[category] then return required_errors[category] end
    if category:match("resume_result$") then return resume_errors end
    return {}
end

local function finite_number(value, label)
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
        label .. " must be a finite number")
    return value
end

local function lower_is_better(key)
    return not (key == "tokens_per_sec" or key:match("_tokens_per_sec$"))
end

local function validate_loss(fields, label, initial, final, required)
    if required or fields[initial] ~= nil or fields[final] ~= nil then
        local before = finite_number(fields[initial], label .. "." .. initial)
        local after = finite_number(fields[final], label .. "." .. final)
        assert(after < before, label .. " loss did not decrease (" .. initial .. ", " .. final .. ")")
    end
end

local function read_log(path)
    local file = assert(io.open(path, "r"), "cannot read Stage 4 log: " .. tostring(path))
    local records = {}
    for line in file:lines() do
        if line:sub(1, 7) == "STAGE4 " then
            local tokens = {}
            for token in line:gmatch("%S+") do tokens[#tokens + 1] = token end
            local category = tokens[2]
            if category and (category:match("_result$") or category:match("_timing_median_ms$")) then
                assert(records[category] == nil, "duplicate Stage 4 record: " .. category)
                local fields = {}
                for index = 3, #tokens do
                    local key, value = tokens[index]:match("^([%w_]+)=(.*)$")
                    if key then
                        assert(fields[key] == nil, "duplicate Stage 4 field: " .. category .. "." .. key)
                        local lower = value:lower()
                        assert(lower ~= "nan" and lower ~= "inf" and lower ~= "-inf" and lower ~= "+inf",
                            "non-finite Stage 4 value: " .. category .. "." .. key .. "=" .. value)
                        local number = tonumber(value)
                        if number ~= nil then
                            fields[key] = finite_number(number, "Stage 4 value " .. category .. "." .. key)
                        else
                            fields[key] = value
                        end
                    end
                end
                records[category] = fields
            end
        end
    end
    file:close()
    return records
end

local function validate_results(records, label)
    local result_count = 0
    for category, fields in pairs(records) do
        if category:match("_result$") then
            result_count = result_count + 1
            assert(fields.passed == "true" or fields.passed_loss_decrease == "true",
                label .. " " .. category .. " did not pass")
            for key, value in pairs(fields) do
                if type(value) == "string" and (value == "true" or value == "false")
                    and (key:find("passed", 1, true) or key:find("match", 1, true)
                        or key:find("parity", 1, true) or key:find("finite", 1, true)
                        or key:find("tied", 1, true) or key == "generated") then
                    assert(value == "true", label .. " " .. category .. " " .. key .. " is false")
                end
            end
            local required = required_error_fields(category)
            for _, key in ipairs(required) do
                assert(fields[key] ~= nil, label .. " " .. category .. " missing required metric " .. key)
            end
            local errors = {}
            for key, value in pairs(fields) do
                if key == "error" or key:match("_error$") then
                    errors[key] = finite_number(value, label .. " " .. category .. "." .. key)
                    assert(value >= 0, label .. " " .. category .. "." .. key .. " must be nonnegative")
                end
            end
            if next(errors) ~= nil or fields.tolerance ~= nil then
                local tolerance = finite_number(fields.tolerance, label .. " " .. category .. ".tolerance")
                assert(tolerance >= 0, label .. " " .. category .. ".tolerance must be nonnegative")
                assert(tolerance <= FIXED_TOLERANCE_BOUND,
                    ("%s %s tolerance %.9g exceeds fixed correctness bound %.9g")
                        :format(label, category, tolerance, FIXED_TOLERANCE_BOUND))
                assert(next(errors) ~= nil, label .. " " .. category .. " has tolerance without a correctness metric")
                for key, value in pairs(errors) do
                    assert(value <= tolerance,
                        ("%s %s %s=%.9g exceeds tolerance %.9g")
                            :format(label, category, key, value, tolerance))
                end
            end
            local result = label .. " " .. category
            local requires_loss = fields.passed_loss_decrease ~= nil
            validate_loss(fields, result, "validation_initial", "validation_final", requires_loss)
            validate_loss(fields, result, "train_initial_avg", "train_final_avg", requires_loss)
            validate_loss(fields, result, "initial_loss", "final_loss")
        elseif category:match("_timing_median_ms$") then
            assert(next(fields) ~= nil, label .. " " .. category .. " has no timing fields")
            for key, value in pairs(fields) do
                local metric = label .. " " .. category .. "." .. key
                value = finite_number(value, metric)
                if lower_is_better(key) then
                    assert(value >= 0, metric .. " must be a nonnegative duration")
                else
                    assert(value > 0, metric .. " must be positive throughput")
                end
            end
        end
    end
    assert(result_count > 0, label .. " contains no Stage 4 result records")
end

local function same_field_set(left, right, category, label)
    for key in pairs(left) do
        assert(right[key] ~= nil, label .. " missing field " .. category .. "." .. key)
    end
    for key in pairs(right) do
        assert(left[key] ~= nil, label .. " unexpected field " .. category .. "." .. key)
    end
end

local function check_candidate(accepted, candidate, allowance)
    assert(type(allowance) == "number" and allowance >= 0 and allowance < math.huge,
        "regression allowance must be a finite non-negative number")
    validate_results(accepted, "accepted")
    validate_results(candidate, "candidate")
    for category in pairs(accepted) do
        if category:match("_result$") or category:match("_timing_median_ms$") then
            assert(candidate[category] ~= nil,
                "candidate missing accepted Stage 4 category: " .. category)
        end
    end
    for category in pairs(candidate) do
        if category:match("_result$") or category:match("_timing_median_ms$") then
            assert(accepted[category] ~= nil,
                "candidate has unexpected Stage 4 category: " .. category)
        end
    end
    for category, baseline in pairs(accepted) do
        if category:match("_result$") then
            local current = candidate[category]
            same_field_set(baseline, current, category, "candidate")
            for key, value in pairs(baseline) do
                if identity_fields[key] or (identity_strings[key] and type(value) == "string") then
                    assert(current[key] == value,
                        ("workload identity mismatch %s.%s: %s vs %s")
                            :format(category, key, tostring(value), tostring(current[key])))
                end
            end
            if baseline.tolerance ~= nil then
                assert(current.tolerance <= baseline.tolerance,
                    ("candidate widened tolerance for %s: accepted=%.9g candidate=%.9g")
                        :format(category, baseline.tolerance, current.tolerance))
            end
        end
    end
    for category, baseline in pairs(accepted) do
        if category:match("_timing_median_ms$") then
            local current = candidate[category]
            local result_category = category:match("^(.*)_timing_median_ms$") .. "_result"
            assert(accepted[result_category] ~= nil and candidate[result_category] ~= nil,
                "timing record lacks paired result identity: " .. category)
            same_field_set(baseline, current, category, "candidate")
            for key, expected in pairs(baseline) do
                local actual = current[key]
                if lower_is_better(key) then
                    assert(actual <= expected * (1 + allowance),
                        ("timing regression %s.%s: accepted=%.6g candidate=%.6g allowance=%.2f%%")
                            :format(category, key, expected, actual, allowance * 100))
                else
                    assert(actual >= expected * (1 - allowance),
                        ("throughput regression %s.%s: accepted=%.6g candidate=%.6g allowance=%.2f%%")
                            :format(category, key, expected, actual, allowance * 100))
                end
            end
        end
    end
end

local command, first, second, third = arg[1], arg[2], arg[3], arg[4]
if command == "check" then
    assert(first and second and third, "usage: regression.lua check ACCEPTED.log CANDIDATE.log ALLOWANCE")
    local accepted, candidate = read_log(first), read_log(second)
    local allowance = assert(tonumber(third), "regression allowance must be a number")
    check_candidate(accepted, candidate, allowance)
    print(("PASS STAGE4 regression check accepted=%s candidate=%s allowance=%g"):format(first, second, allowance))
    return
end
assert(command == "accept" and first and second and third == "--confirm-accepted-change",
    "usage: regression.lua check ACCEPTED.log CANDIDATE.log ALLOWANCE | accept CANDIDATE.log NEW_ACCEPTED.log --confirm-accepted-change")
local probe = io.open(second, "rb")
if probe then probe:close() die("accepted Stage 4 baseline path already exists: " .. tostring(second)) end
local records = read_log(first)
validate_results(records, "candidate")
local input = assert(io.open(first, "rb"))
local content = input:read("*a")
input:close()
local output = assert(io.open(second, "wb"))
output:write(content)
output:close()
print(("ACCEPTED STAGE4 baseline written to %s at %s; previous files were not modified")
    :format(second, os.date("!%Y-%m-%dT%H:%M:%SZ")))
