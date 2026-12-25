-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Stage 4 correctness/timing regression checker.
-- Usage:
--   luajit benchmarks/stage4/regression.lua check ACCEPTED.log CANDIDATE.log ALLOWANCE
--   luajit benchmarks/stage4/regression.lua accept CANDIDATE.log NEW_ACCEPTED.log --confirm-accepted-change

local function die(message) error(message, 0) end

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
                        local number = tonumber(value)
                        fields[key] = number ~= nil and number or value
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
            if fields.tolerance ~= nil then
                assert(type(fields.tolerance) == "number" and fields.tolerance >= 0,
                    label .. " " .. category .. " has invalid tolerance")
                for key, value in pairs(fields) do
                    if key:match("_error$") or key == "error" then
                        assert(type(value) == "number" and math.abs(value) <= fields.tolerance,
                            ("%s %s %s=%.9g exceeds tolerance %.9g"):format(label, category, key, value, fields.tolerance))
                    end
                end
            end
            if fields.validation_initial and fields.validation_final then
                assert(fields.validation_final < fields.validation_initial,
                    label .. " " .. category .. " validation did not decrease")
            end
            if fields.train_initial_avg and fields.train_final_avg then
                assert(fields.train_final_avg < fields.train_initial_avg,
                    label .. " " .. category .. " training loss did not decrease")
            end
            for key, value in pairs(fields) do
                if type(value) == "string" and (value == "true" or value == "false")
                    and (key:find("passed", 1, true) or key:find("match", 1, true)
                        or key:find("parity", 1, true) or key:find("finite", 1, true)
                        or key:find("tied", 1, true) or key == "generated") then
                    assert(value == "true", label .. " " .. category .. " " .. key .. " is false")
                end
            end
        end
    end
    assert(result_count > 0, label .. " contains no Stage 4 result records")
end

local function lower_is_better(key)
    return not (key == "tokens_per_sec" or key:match("_tokens_per_sec$"))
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
    local regressions = {}
    for category, baseline in pairs(accepted) do
        if category:match("_timing_median_ms$") then
            local current = candidate[category]
            for key, expected in pairs(baseline) do
                if type(expected) == "number" then
                    local actual = current[key]
                    assert(type(actual) == "number", "candidate missing timing field " .. category .. "." .. key)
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
    assert(#regressions == 0, table.concat(regressions, "\n"))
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
