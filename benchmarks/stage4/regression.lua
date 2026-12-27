-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Stage 4 correctness/timing regression checker.
-- Usage:
--   luajit benchmarks/stage4/regression.lua validate CANDIDATE.log WORKLOAD DEVICE
--   luajit benchmarks/stage4/regression.lua check ACCEPTED.log CANDIDATE.log ALLOWANCE
--   luajit benchmarks/stage4/regression.lua accept CANDIDATE.log NEW_ACCEPTED.log --confirm-accepted-change

local files = require("snowmoon.core.checkpoint_file")
local checks = require("benchmarks.stage4.regression_checks")
local json = require("snowmoon.core.json")

local function fixture(name)
    return files.with_file("benchmarks/stage4/" .. name, "rb", function(file)
        return json.decode(assert(file:read("*a")))
    end)
end

local command, first, second, third = arg[1], arg[2], arg[3], arg[4]
if command == "validate-cache" then
    assert(#arg == 3, "usage: regression.lua validate-cache CANDIDATE.log DEVICE")
    require("benchmarks.stage4.pretrained_cache_contract")(first, second, fixture("tinystories_reference.json"))
    print(("PASS STAGE4 pretrained cache contract device=%s candidate=%s"):format(second, first))
    return
end
if command == "validate" then
    assert(#arg == 4, "usage: regression.lua validate CANDIDATE.log WORKLOAD DEVICE")
    checks.validate_pretrained(first, second, third, fixture(checks.fixture_filename(second)))
    print(("PASS STAGE4 pretrained contract workload=%s device=%s candidate=%s"):format(second, third, first))
    return
end
if command == "check" then
    assert(first and second and third, "usage: regression.lua check ACCEPTED.log CANDIDATE.log ALLOWANCE")
    assert(files.absolute(first) ~= files.absolute(second), "accepted and candidate logs must be distinct files")
    local accepted, candidate = checks.read_log(first), checks.read_log(second)
    local allowance = assert(tonumber(third), "regression allowance must be a number")
    checks.check_candidate(accepted, candidate, allowance)
    print(("PASS STAGE4 regression check accepted=%s candidate=%s allowance=%g"):format(first, second, allowance))
    return
end
assert(command == "accept" and first and second and third == "--confirm-accepted-change",
    "usage: regression.lua check ACCEPTED.log CANDIDATE.log ALLOWANCE | accept CANDIDATE.log NEW_ACCEPTED.log --confirm-accepted-change")
local records = checks.read_log(first)
checks.validate_results(records, "candidate")
local content = files.with_file(first, "rb", function(file) return assert(file:read("*a")) end)
files.atomic_write(files.destination(second), function(output) assert(output:write(content)) end, false)
print(("ACCEPTED STAGE4 baseline written to %s at %s; previous files were not modified")
    :format(second, os.date("!%Y-%m-%dT%H:%M:%SZ")))
