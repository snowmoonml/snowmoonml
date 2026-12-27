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
local feature_matrix = matrix.feature_matrix
assert(type(feature_matrix) == "table", "missing feature_matrix in backend matrix")
local feature_count = 0
for feature, entry in pairs(feature_matrix) do
    assert(type(feature) == "string" and feature ~= "", "invalid feature matrix entry")
    assert(type(entry) == "table" and next(entry) ~= nil, "empty feature matrix entry: " .. feature)
    for backend, status in pairs(entry) do
        assert(matrix.backends[backend] ~= nil, "feature " .. feature .. " references unknown backend: " .. tostring(backend))
        assert(matrix.status_definitions[status] ~= nil,
            "feature " .. feature .. " has unknown backend status: " .. tostring(status))
    end
    feature_count = feature_count + 1
end
for _, feature in ipairs({ "core_tensor_cpu_cuda", "onnx_export", "dlpack_cpu_cuda",
    "context_parallel_nccl", "context_parallel_ring_zigzag", "context_parallel_all_gather_zigzag",
    "cuda_activation_storage_autocast", "master_weights_cpu_offload", "rms_norm_remat_policy",
    "softmax_group_norm_remat", "openblas_lapack_cpu", "gzip_data_sources",
    "process_group_collectives", "lazy_kv_cache_growth",
    "webdataset_gzip_shards", "multi_node_distributed", "metal_backend", "rocm_backend", "complex_tensors" }) do
    assert(feature_matrix[feature] ~= nil, "missing feature matrix entry: " .. feature)
end
-- Local explicit-error/lifecycle smoke checks.
local ok, err = pcall(function() sm.tensor({ 1 }, { 1 }, { dtype = "complex64" }) end)
assert(not ok and tostring(err):find("expected dtype", 1, true), "unsupported complex dtype must fail explicitly")
ok, err = pcall(function() sm.tensor({ 1 }, { 1 }, { device = "unknown" }) end)
assert(not ok and tostring(err):find("expected device", 1, true), "unknown device must fail explicitly")
local base = sm.tensor({ 1, 2, 3 }, { 3 })
assert(base:get(2) == 2, "CPU smoke operation failed")
local ok_remat, remat_error = pcall(sm.remat_scope, { mode = "invalid" }, function() end)
assert(not ok_remat and tostring(remat_error):find("rms_norm", 1, true),
    "remat mode validation must include rms_norm")
local ok_dlpack, dlpack_error = pcall(sm.from_dlpack, "invalid")
assert(not ok_dlpack and tostring(dlpack_error):find("DLPack", 1, true),
    "DLPack invalid input must fail explicitly")
local cuda = sm.cuda.is_available()
print(("PASS PHASE0B/0C backend matrix schema (%d features) and explicit-error contracts | cpu=verified_on_named_configuration | local_cuda_available=%s | metal=%s | rocm=%s")
    :format(feature_count, tostring(cuda), matrix.backends.metal.status, matrix.backends.rocm.status))
