-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local files = require("snowmoon.core.checkpoint_file")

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
    parameters = true,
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
local pretrained_contracts = {
    pretrained = {
        fixture = "tinystories_reference.json",
        counts = { "tokens" },
        tolerance = { cpu = 2e-4, cuda = 5e-4 },
        flags = { "generated", "tokenizer_ids_match", "generation_single_match", "generation_batch_cache_parity",
            "generation_batch_row1_match", "generation_batch_row2_match", "generation_beam_cache_parity",
            "generation_batch_beam_cache_parity" },
        timing = { "prefill_batch1", "decode_per_token_batch1", "prefill_tokens_per_sec", "decode_tokens_per_sec" },
    },
    pretrained_finetune = {
        fixture = "tinystories_finetune_reference.json",
        counts = { "tokens", "parameters" },
        tolerance = { cpu = 5e-4, cuda = 1e-3 },
        flags = { "tied_embeddings", "all_gradients_finite", "checkpoint_tied" },
        durations = { "forward_ms", "backward_ms" },
    },
    pretrained_long = {
        fixture = "tinystories_long_reference.json",
        counts = { "length", "window" },
        tolerance = { cpu = 4e-4, cuda = 1e-3 },
        durations = { "cold_full_forward_ms", "warm_full_forward_ms" },
    },
}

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

local function validate_timing(key, value, label)
    value = finite_number(value, label)
    if lower_is_better(key) then
        assert(value >= 0, label .. " must be a nonnegative duration")
    else
        assert(value > 0, label .. " must be positive throughput")
    end
end

local function validate_loss(fields, label, initial, final, required)
    if required or fields[initial] ~= nil or fields[final] ~= nil then
        local before = finite_number(fields[initial], label .. "." .. initial)
        local after = finite_number(fields[final], label .. "." .. final)
        assert(after < before, label .. " loss did not decrease (" .. initial .. ", " .. final .. ")")
    end
end

local function read_log(path, strict)
    local records = {}
    files.with_file(path, "r", function(file)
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
                        assert(not strict or (key and value ~= ""), "malformed Stage 4 field in " .. category)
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
    end)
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
            local workload = category:match("^(.*)_result$")
            local contract = pretrained_contracts[workload]
            for _, key in ipairs(contract and contract.durations or {}) do
                if fields[key] ~= nil then validate_timing(key, fields[key], result .. "." .. key) end
            end
            local requires_loss = fields.passed_loss_decrease ~= nil
            validate_loss(fields, result, "validation_initial", "validation_final", requires_loss)
            validate_loss(fields, result, "train_initial_avg", "train_final_avg", requires_loss)
            validate_loss(fields, result, "initial_loss", "final_loss")
        elseif category:match("_timing_median_ms$") then
            assert(next(fields) ~= nil, label .. " " .. category .. " has no timing fields")
            for key, value in pairs(fields) do
                validate_timing(key, value, label .. " " .. category .. "." .. key)
            end
        end
    end
    assert(result_count > 0, label .. " contains no Stage 4 result records")
end

local function fixture_filename(workload)
    local contract = assert(pretrained_contracts[workload], "unknown pretrained workload: " .. tostring(workload))
    return contract.fixture
end

local function validate_rate(duration, rate, tokens, label)
    assert(duration > 0, label .. " duration must be positive")
    -- Logs round milliseconds to 0.001 and tokens per second to 0.01.
    local allowance = duration * 0.005 + rate * 0.0005 + 0.000003
    assert(math.abs(duration * rate - tokens * 1000) <= allowance,
        label .. " throughput does not match duration and token count")
end

local function validate_workload(result, timing, workload, fixture)
    if workload == "pretrained" then
        local prompt = fixture.prompts and fixture.prompts[1]
        assert(prompt and result.tokens == #prompt.engine_ids, "pretrained token count differs from archived prompt")
        validate_rate(timing.prefill_batch1, timing.prefill_tokens_per_sec, result.tokens, "pretrained prefill")
        validate_rate(timing.decode_per_token_batch1, timing.decode_tokens_per_sec, 1, "pretrained decode")
    elseif workload == "pretrained_finetune" then
        assert(result.tokens == #fixture.engine_ids, "fine-tune token count differs from archived prompt")
        assert(fixture.parameter_count == nil or result.parameters == fixture.parameter_count,
            "fine-tune parameter count differs from archived fixture")
        local loss = finite_number(result.loss, "fine-tune loss")
        local reference = finite_number(fixture.loss, "archived fine-tune loss")
        local reported = finite_number(result.fixture_loss, "reported fine-tune fixture loss")
        assert(loss >= 0 and reference >= 0 and math.abs(reported - reference) <= 5.1e-10,
            "fine-tune loss differs from archived fixture")
        local delta = math.abs(loss - reference)
        -- The result prints loss and its error to nine significant digits.
        local rounding = math.max(1, loss, reference) * 5e-9 + 1e-9
        assert(math.abs(delta - result.loss_error) <= rounding, "fine-tune loss error disagrees with logged loss")
        assert(delta <= result.tolerance + rounding, "fine-tune loss exceeds tolerance")
    else
        local length, window = fixture.sequence_length, fixture.window_size
        local split = fixture.prefill_split or 200
        assert(result.length == length and result.window == window and length > window
            and result.splits == ("%d,%d"):format(split, length - split) and split > 0 and split < length,
            "long-context length, window, or split differs from archived fixture")
    end
end

local function validate_pretrained(path, workload, device, fixture)
    local contract = assert(pretrained_contracts[workload], "unknown pretrained workload: " .. tostring(workload))
    assert(device == "cpu" or device == "cuda", "pretrained validation expects cpu or cuda")
    local records = read_log(path, true)
    local category, timing_category = workload .. "_result", workload .. "_timing_median_ms"
    validate_results(records, "candidate")
    local result = assert(records[category], "candidate missing expected Stage 4 category: " .. category)
    assert(result.passed == "true" and result.device == device, "candidate workload or device did not match " .. device)
    assert(result.tolerance <= contract.tolerance[device], "candidate widened the pinned " .. workload .. " tolerance")
    assert(result.model == fixture.model and result.revision == fixture.revision, "candidate model or revision mismatch")
    for _, field in ipairs(contract.counts) do
        local count = finite_number(result[field], category .. "." .. field)
        assert(count > 0 and count % 1 == 0, category .. "." .. field .. " must be a positive integer")
    end
    for _, field in ipairs(contract.flags or {}) do
        assert(result[field] == "true", category .. " missing true " .. field)
    end
    for _, field in ipairs(contract.durations or {}) do
        validate_timing(field, result[field], category .. "." .. field)
        assert(result[field] > 0, category .. "." .. field .. " must be a positive duration")
    end
    local timing
    if contract.timing then
        timing = assert(records[timing_category], "candidate missing timing record " .. timing_category)
        for _, field in ipairs(contract.timing) do
            validate_timing(field, timing[field], timing_category .. "." .. field)
        end
    end
    for name in pairs(records) do
        assert(name == category or (contract.timing and name == timing_category),
            "candidate has unexpected Stage 4 category: " .. name)
    end
    validate_workload(result, timing, workload, fixture)
end

local function same_field_set(left, right, category, label)
    for key in pairs(left) do
        assert(right[key] ~= nil, label .. " missing field " .. category .. "." .. key)
    end
    for key in pairs(right) do
        assert(left[key] ~= nil, label .. " unexpected field " .. category .. "." .. key)
    end
end

local function compare_timing(key, actual, expected, allowance, label)
    local lower = lower_is_better(key)
    local ok = lower and actual <= expected * (1 + allowance)
        or not lower and actual >= expected * (1 - allowance)
    assert(ok, ("%s regression %s: accepted=%.6g candidate=%.6g allowance=%.2f%%")
        :format(lower and "timing" or "throughput", label, expected, actual, allowance * 100))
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
            local contract = pretrained_contracts[category:match("^(.*)_result$")]
            for _, key in ipairs(contract and contract.durations or {}) do
                if baseline[key] ~= nil then
                    compare_timing(key, current[key], baseline[key], allowance, category .. "." .. key)
                end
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
                compare_timing(key, current[key], expected, allowance, category .. "." .. key)
            end
        end
    end
end

return {
    fixture_filename = fixture_filename,
    read_log = read_log,
    validate_results = validate_results,
    validate_pretrained = validate_pretrained,
    check_candidate = check_candidate,
}
