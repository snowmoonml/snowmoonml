-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local precision = {}
local scopes = setmetatable({}, { __mode = "k" })
local main_thread = {}
local active = 0

function precision.get(kind)
    if active == 0 then return "float32" end
    local scope = scopes[coroutine.running() or main_thread]
    return scope and scope[kind] or "float32"
end

function precision.is_deterministic()
    if active == 0 then return false end
    local scope = scopes[coroutine.running() or main_thread]
    return scope ~= nil and scope.deterministic == true
end

function precision.require_builtin_cuda(device, operation)
    assert(device ~= "cuda" or not precision.is_deterministic(),
        operation .. " has no verified deterministic implementation on cuda")
end

local function restore(thread, previous, ok, ...)
    if previous == nil then active = active - 1 end
    scopes[thread] = previous
    if not ok then error((...), 0) end
    return ...
end

function precision.scope(kind, dtype, fn, ...)
    capture.require_eager("changing precision")
    assert(dtype == "float32" or dtype == "bfloat16" or (kind == "matmul" and dtype == "float16"),
        "expected float32 or bfloat16 precision")
    assert(type(fn) == "function", "precision scope expects a function")
    local thread = coroutine.running() or main_thread
    local previous = scopes[thread]
    local next_scope = precision.modes()
    next_scope[kind] = dtype
    if kind == "autocast" then next_scope.activations = "float32" end
    if previous == nil then active = active + 1 end
    scopes[thread] = next_scope
    return restore(thread, previous, pcall(fn, ...))
end

function precision.activation_scope(dtype, fn, ...)
    capture.require_eager("changing precision")
    assert(dtype == "float32" or dtype == "bfloat16" or dtype == "float16",
        "expected float32, bfloat16, or float16 activation storage")
    assert(type(fn) == "function", "precision scope expects a function")
    local modes = precision.modes()
    modes.autocast, modes.activations = dtype, dtype
    return precision.restore_modes(modes, fn, ...)
end

function precision.deterministic(fn, ...)
    capture.require_eager("changing CUDA determinism")
    replay.reject("changing CUDA determinism")
    assert(type(fn) == "function", "CUDA determinism scope expects a function")
    local modes = precision.modes()
    modes.deterministic = true
    return precision.restore_modes(modes, fn, ...)
end

function precision.restore_modes(modes, fn, ...)
    local thread = coroutine.running() or main_thread
    local previous = scopes[thread]
    if previous == nil then active = active + 1 end
    scopes[thread] = modes
    return restore(thread, previous, pcall(fn, ...))
end

function precision.activation_storage(device_name, format, active)
    if active or device_name ~= "cuda" or format ~= "float32" then return nil end
    local storage = precision.get("activations")
    if storage == "bfloat16" or storage == "float16" then return storage end
end

function precision.modes()
    return { matmul = precision.get("matmul"), autocast = precision.get("autocast"),
        activations = precision.get("activations"),
        deterministic = precision.is_deterministic() }
end

return precision
