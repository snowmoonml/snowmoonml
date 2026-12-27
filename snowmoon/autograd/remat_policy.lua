-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local policy = {}
local modes = { off = true, auto = true, gelu = true, relu = true, silu = true, batch_norm = true, layer_norm = true, rms_norm = true, group_norm = true, normalize = true, softmax = true, attention = true }
local scopes = setmetatable({}, { __mode = "k" })
local main_thread = {}

function policy.scope(options, fn, ...)
    capture.require_eager("setting the remat policy")
    replay.reject("changing the remat policy")
    if type(options) == "string" then options = { mode = options } end
    assert(type(options) == "table" and type(fn) == "function", "remat_scope expects options and a function")
    for key in pairs(options) do
        assert(key == "mode" or key == "min_bytes" or key == "report", "unknown remat option: " .. tostring(key))
    end
    local mode = options.mode
    assert(modes[mode], "expected off, auto, gelu, relu, silu, batch_norm, layer_norm, rms_norm, group_norm, normalize, softmax, or attention remat mode")
    local min_bytes = options.min_bytes == nil and 2^20 or options.min_bytes
    assert(type(min_bytes) == "number" and min_bytes >= 0 and min_bytes < 2^53 and min_bytes % 1 == 0,
        "remat min_bytes must be a nonnegative integer")
    assert(options.report == nil or type(options.report) == "table", "remat report must be a table")
    local thread = coroutine.running() or main_thread
    local previous = scopes[thread]
    scopes[thread] = { mode = mode, min_bytes = min_bytes, report = options.report, workspace = {} }
    local function restore(ok, ...)
        scopes[thread] = previous
        if not ok then error((...), 0) end
        return ...
    end
    return restore(pcall(fn, ...))
end

function policy.select(name, bytes, default)
    if replay.current() then return false end
    local scope = scopes[coroutine.running() or main_thread]
    if not scope then return default end
    if scope.mode ~= name and (scope.mode ~= "auto" or bytes < scope.min_bytes) then return false end
    if scope.report then scope.report[name] = (scope.report[name] or 0) + 1 end
    return true, scope.workspace
end

return policy
