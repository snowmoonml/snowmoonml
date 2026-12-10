local capture = {}
local active_thread, active_record

function capture.current()
    if active_record and coroutine.running() == active_thread then
        return active_record
    end
end

function capture.require_eager(operation)
    if capture.current() then
        error(operation .. " is unavailable inside sm.jit", 2)
    end
end

local function finish(thread, previous_thread, previous_record, ok, ...)
    active_thread, active_record = previous_thread, previous_record
    if not ok then error((...), 0) end
    assert(coroutine.status(thread) == "dead", "sm.jit functions cannot yield")
    return ...
end

function capture.run(record, fn, ...)
    capture.require_eager("nested capture")
    local thread = coroutine.create(fn)
    local previous_thread, previous_record = active_thread, active_record
    active_thread, active_record = thread, record
    return finish(thread, previous_thread, previous_record, coroutine.resume(thread, ...))
end

return capture
