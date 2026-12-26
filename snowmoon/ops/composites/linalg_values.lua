-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local cpu_eigh = require("snowmoon.backend.cpu.eigh")
local cpu_svd = require("snowmoon.backend.cpu.svd")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local values = {}

local function require_float_tensor(value, name)
    local state = assert(tensor.state(value), name .. " expects a tensor")
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64", name .. " supports float32 and float64 tensors")
    return state
end

local function validate_options(options, name, allow_uplo, allow_full)
    if options == nil then return {} end
    assert(type(options) == "table", name .. " options must be a table")
    for key in pairs(options) do
        assert(key == "sweeps" or key == "tol" or (allow_uplo and key == "uplo")
            or (allow_full and key == "full_matrices"),
            "unknown " .. name .. " option: " .. tostring(key))
    end
    if options.uplo ~= nil then
        assert(options.uplo == "L" or options.uplo == "U", name .. " uplo must be 'L' or 'U'")
    end
    if options.full_matrices ~= nil then
        assert(type(options.full_matrices) == "boolean", name .. " full_matrices must be a boolean")
    end
    if options.tol ~= nil then
        assert(type(options.tol) == "number" and options.tol > 0 and options.tol < math.huge,
            name .. " tol must be a positive finite number")
        assert(not capture.current() and not replay.current(),
            name .. " tol is unavailable during JIT capture or replay")
    end
    return options
end

local function direct_allowed(input, state)
    return state.buffer.device == "cpu" and layout.is_contiguous(state)
        and not capture.current() and not replay.current()
        and not registry.tracked(input) and not registry.forward_active() and not registry.higher_order()
end

function values.svdvals(input, options)
    local state = require_float_tensor(input, "linalg.svdvals")
    local shape = state.shape
    local rank = #shape
    assert(rank >= 2, "linalg.svdvals expects a matrix with at least two dimensions")
    local rows, columns = shape[rank - 1], shape[rank]
    assert(rows > 0 and columns > 0, "linalg.svdvals expects a non-empty matrix")
    local batch_shape = {}
    for index = 1, rank - 2 do
        assert(shape[index] > 0, "linalg.svdvals batch dimensions must be positive")
        batch_shape[index] = shape[index]
    end
    options = validate_options(options, "linalg.svdvals", false, true)
    local k = math.min(rows, columns)
    local sweeps = options.sweeps == nil and math.min(12, math.max(4, k)) or options.sweeps
    assert(type(sweeps) == "number" and sweeps >= 1 and sweeps < 2^53 and sweeps % 1 == 0,
        "linalg.svdvals sweeps must be a positive exact integer")
    if direct_allowed(input, state) then
        local batches = 1
        for index = 1, #batch_shape do batches = batches * batch_shape[index] end
        local value_shape = {}
        for index = 1, #batch_shape do value_shape[index] = batch_shape[index] end
        value_shape[#value_shape + 1] = k
        local singular = tensor.empty(value_shape, "cpu", state.buffer.dtype)
        if cpu_svd.values(state, tensor.state(singular), batches, rows, columns, sweeps, options.tol) then
            return singular
        end
    end
    local _, singular = require("snowmoon.ops.composites.linalg").svd(input, options)
    return singular
end

function values.eigvalsh(input, options)
    local state = require_float_tensor(input, "linalg.eigvalsh")
    local shape = state.shape
    local rank = #shape
    assert(rank >= 2 and shape[rank - 1] == shape[rank],
        "linalg.eigvalsh expects a square matrix on the trailing two dimensions")
    local n = shape[rank]
    assert(n > 0, "linalg.eigvalsh expects a non-empty matrix")
    local batch_shape = {}
    for index = 1, rank - 2 do
        assert(shape[index] > 0, "linalg.eigvalsh batch dimensions must be positive")
        batch_shape[index] = shape[index]
    end
    options = validate_options(options, "linalg.eigvalsh", true, false)
    local sweeps = options.sweeps == nil and math.min(12, math.max(4, n)) or options.sweeps
    assert(type(sweeps) == "number" and sweeps >= 1 and sweeps < 2^53 and sweeps % 1 == 0,
        "linalg.eigvalsh sweeps must be a positive exact integer")
    if options.uplo == nil and direct_allowed(input, state) then
        local batches = 1
        for index = 1, #batch_shape do batches = batches * batch_shape[index] end
        local value_shape = {}
        for index = 1, #batch_shape do value_shape[index] = batch_shape[index] end
        value_shape[#value_shape + 1] = n
        local eigenvalues = tensor.empty(value_shape, "cpu", state.buffer.dtype)
        if cpu_eigh.values(state, tensor.state(eigenvalues), batches, n, sweeps, options.tol) then
            return eigenvalues
        end
    end
    local eigenvalues = require("snowmoon.ops.composites.linalg").eigh(input, options)
    return eigenvalues
end

return values
