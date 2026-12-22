-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local replay = {}
local scopes = setmetatable({}, { __mode = "k" })
local main_thread = {}

function replay.current()
    return scopes[coroutine.running() or main_thread]
end

function replay.reject(operation)
    assert(not replay.current(), operation .. " is unavailable in a remat region")
end

function replay.scope(check, fn, ...)
    replay.reject("nested remat")
    local thread = coroutine.running() or main_thread
    scopes[thread] = check
    local ok, result = pcall(fn, ...)
    scopes[thread] = nil
    if not ok then error(result, 0) end
    return result
end

return replay
