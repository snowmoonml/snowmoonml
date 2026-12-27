-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local json = require("snowmoon.core.json")
local files = require("snowmoon.core.checkpoint_file")
local directory, build_id, version, required_status = unpack(arg)
local expect_cuda = required_status == "0"
assert(expect_cuda or required_status == "2", "invalid CUDA doctor exit status")

local function report(name, ok)
    local result = json.decode(files.with_file(directory .. "/" .. name .. ".json", "rb", function(file)
        return assert(file:read("*a"))
    end))
    assert(result.format == 1 and result.ok == ok and type(result.checks) == "table",
        "invalid doctor status or format in " .. name)
    return result
end

local function assert_installation(result)
    local runtime, cpu = result.checks.runtime, result.checks.cpu
    assert(runtime.status == "ok" and runtime.gc64 == true and runtime.version == jit.version)
    assert(cpu.status == "ok" and cpu.version == version
        and cpu.path == package.searchpath("snowmoon", package.path))
    assert(result.build.format == 1 and result.build.id == build_id)
end

local default = report("doctor", true)
assert_installation(default)
assert(default.checks.cuda.required == false
    and (default.checks.cuda.status == "ok" or default.checks.cuda.status == "warning"))
local required = report("required", expect_cuda)
assert_installation(required)
local cuda = required.checks.cuda
assert(cuda.required == true and cuda.status == (expect_cuda and "ok" or "error"))
if expect_cuda then
    assert(type(cuda.gpu) == "string" and cuda.gpu ~= "" and type(cuda.capability) == "string"
        and type(cuda.target) == "string" and cuda.target:match("^compute_%d+$"))
else
    assert(type(cuda.message) == "string" and cuda.message ~= "")
end

for _, problem in ipairs({ { "usage", "arguments" }, { "runtime", "runtime" } }) do
    local check = report(problem[1], false).checks[problem[2]]
    assert(check.status == "error" and type(check.message) == "string" and check.message ~= "")
end
print("PASS installed doctor JSON format 1, build ID, runtime, CPU, and CUDA status")
