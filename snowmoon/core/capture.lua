-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = {}
local active_thread, active_record, active_name

function capture.current()
    if active_record and coroutine.running() == active_thread then
        return active_record, active_name
    end
end

function capture.require_eager(operation)
    if capture.current() then
        error(operation .. " is unavailable inside " .. active_name, 2)
    end
end

local function finish(thread, previous_thread, previous_record, previous_name, ok, ...)
    local name = active_name
    active_thread, active_record, active_name = previous_thread, previous_record, previous_name
    if not ok then error((...), 0) end
    assert(coroutine.status(thread) == "dead", name .. " functions cannot yield")
    return ...
end

function capture.run(name, record, fn, ...)
    local thread = coroutine.create(fn)
    local previous_thread, previous_record, previous_name = active_thread, active_record, active_name
    active_thread, active_record, active_name = thread, record, name
    return finish(thread, previous_thread, previous_record, previous_name, coroutine.resume(thread, ...))
end

return capture
