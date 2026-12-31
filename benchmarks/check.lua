-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local contract = require("benchmarks.contract")

local command, policy_path, result_path = unpack(arg)
if arg[1] == "--help" or #arg == 0 then
    print("Usage: snowmoon run benchmarks/check.lua validate POLICY.json\n"
        .. "       snowmoon run benchmarks/check.lua preflight POLICY.json PLAN.json\n"
        .. "       snowmoon run benchmarks/check.lua check POLICY.json RESULT.json")
    os.exit(0)
end
local ok, outcome = pcall(function()
    assert((command == "validate" and #arg == 2) or ((command == "check" or command == "preflight") and #arg == 3),
        "see --help for usage")
    local policy = contract.read_json(policy_path)
    contract.validate_policy(policy)
    if command == "validate" then return { ok = true, case = policy.case } end
    local record = contract.read_json(result_path)
    local validate_record = command == "preflight" and contract.preflight or contract.check
    local failures, unavailable = validate_record(policy, record)
    return { ok = #failures == 0, case = policy.case, runtime = record.runtime,
        failures = failures, unavailable = unavailable }
end)
if not ok then
    io.stderr:write("benchmark: " .. tostring(outcome) .. "\n")
    os.exit(2)
end
print(json.encode(outcome))
os.exit(outcome.ok and 0 or 1)
