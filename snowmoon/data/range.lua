-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

local methods = {}
local metatable = { __index = methods }

local function finite(value, label)
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
        "range source " .. label .. " must be finite")
    return value
end

local function assert_open(self)
    assert(not self._closed, "range source is closed")
end

function methods:fingerprint()
    assert_open(self)
    return self._identity
end

function methods:initial_cursor()
    assert_open(self)
    return 0
end

function methods:validate_cursor(offset)
    assert_open(self)
    assert(type(offset) == "number" and offset >= 0 and offset <= self._count and offset % 1 == 0,
        "invalid range source cursor")
end

function methods:read(offset)
    assert_open(self)
    self:validate_cursor(offset)
    if offset == self._count then return nil end
    return self._first + offset * self._step, offset + 1
end

function methods:close()
    if self._closed then return end
    self._closed = true
end

return function(first, stop, step)
    capture.require_eager("opening a range source")
    replay.reject("opening a range source")
    first = finite(first, "first")
    stop = finite(stop, "stop")
    if step == nil then step = 1 end
    step = finite(step, "step")
    assert(step ~= 0, "range source step must be nonzero")
    local count = 0
    if step > 0 and first < stop then
        count = math.floor((stop - first) / step)
        if first + count * step >= stop then count = count - 1 end
        count = count + 1
        if first + count * step < stop then count = count + 1 end
        if first + (count - 1) * step >= stop then count = count - 1 end
    elseif step < 0 and first > stop then
        count = math.floor((first - stop) / (-step))
        if first + count * step <= stop then count = count - 1 end
        count = count + 1
        if first + count * step > stop then count = count + 1 end
        if first + (count - 1) * step <= stop then count = count - 1 end
    end
    assert(count >= 0 and count < 2^53 and count % 1 == 0, "range source count exceeds exact integer range")
    local identity = ("range-v1:first=%.17g:stop=%.17g:step=%.17g:count=%.0f"):format(first, stop, step, count)
    return setmetatable({ _first = first, _stop = stop, _step = step, _count = count,
        _identity = identity, _closed = false }, metatable)
end
