-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Validate the Phase 0C backend matrix schema and local explicit-error contracts.
local sm = require("snowmoon")
local json = require("snowmoon.core.json")
local path = arg[1] or "benchmarks/phase0b/backend_matrix.json"
local file = assert(io.open(path, "r"), "cannot open backend matrix: " .. tostring(path))
local matrix = json.decode(file:read("*a"))
file:close()
local required = {
    verified_on_named_configuration = true,
    implemented_not_verified = true,
    test_unavailable_infrastructure = true,
    unsupported_by_design = true,
}
for key, value in pairs(required) do assert(matrix.status_definitions[key] ~= nil, "missing status definition " .. key) end
for _, backend in ipairs({ "cpu", "cuda", "metal", "rocm" }) do
    local entry = matrix.backends[backend]
    assert(type(entry) == "table" and entry.status and matrix.status_definitions[entry.status],
        "invalid backend matrix entry: " .. backend)
end
-- Local explicit-error/lifecycle smoke checks.
local ok, err = pcall(function() sm.tensor({ 1 }, { 1 }, { dtype = "complex64" }) end)
assert(not ok and tostring(err):find("expected dtype", 1, true), "unsupported complex dtype must fail explicitly")
ok, err = pcall(function() sm.tensor({ 1 }, { 1 }, { device = "unknown" }) end)
assert(not ok and tostring(err):find("expected device", 1, true), "unknown device must fail explicitly")
local base = sm.tensor({ 1, 2, 3 }, { 3 })
assert(base:get(2) == 2, "CPU smoke operation failed")
local cuda = sm.cuda.is_available()
print(("PASS PHASE0B/0C backend matrix schema and explicit-error contracts | cpu=verified_on_named_configuration | local_cuda_available=%s | metal=%s | rocm=%s")
    :format(tostring(cuda), matrix.backends.metal.status, matrix.backends.rocm.status))
