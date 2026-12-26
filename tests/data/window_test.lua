-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function flatten(windows)
    local result = {}
    for _, window in ipairs(windows) do
        for _, entry in ipairs(window) do result[#result + 1] = entry end
    end
    return result
end

local windowed = sm.data.window(sm.data.range(1, 6), { size = 3 })
assert(windowed:fingerprint() == "window-v1:size=3:stride=1:range-v1:first=1:stop=6:step=1:count=5")
local cursor, windows = windowed:initial_cursor(), {}
while true do
    local window, next_cursor = windowed:read(cursor)
    if window == nil then break end
    windows[#windows + 1] = window
    cursor = next_cursor
end
assert(#windows == 3)
assert(windowed:read(windowed:initial_cursor()) ~= nil)
windowed:close()
assert(windows[1][1] == 1 and windows[1][3] == 3 and windows[3][1] == 3 and windows[3][3] == 5)
assert(#flatten(windows) == 9)
local strided = sm.data.window(sm.data.range(1, 7), { size = 2, stride = 2 })
local result = {}
local c = strided:initial_cursor()
while true do
    local r, n = strided:read(c)
    if r == nil then break end
    result[#result + 1] = r
    c = n
end
assert(#result == 3 and result[1][2] == 2 and result[3][2] == 6)
local large_stride = sm.data.window(sm.data.range(1, 4), { size = 2, stride = 3 })
local first = large_stride:read(large_stride:initial_cursor())
assert(first[1] == 1 and first[2] == 2)
local second, next_cursor = large_stride:read(large_stride:initial_cursor())
assert(second[1] == 1)
local cursor2 = large_stride:initial_cursor()
local w1, nc1 = large_stride:read(cursor2)
local w2, nc2 = large_stride:read(nc1)
assert(w2 == nil)
local non_dropping = sm.data.window(sm.data.range(1, 6), { size = 3, stride = 1, drop_last = false })
assert(non_dropping:fingerprint() == "window-v1:size=3:stride=1:drop_last=0:range-v1:first=1:stop=6:step=1:count=5")
local tail_cursor, tail_windows = non_dropping:initial_cursor(), {}
while true do
    local window, next_cursor = non_dropping:read(tail_cursor)
    if window == nil then break end
    tail_windows[#tail_windows + 1] = window
    tail_cursor = next_cursor
end
assert(#tail_windows == 4 and #tail_windows[4] == 2
    and tail_windows[4][1] == 4 and tail_windows[4][2] == 5)
local saved_cursor = non_dropping:read(non_dropping:initial_cursor())
local resumed = non_dropping:read(select(2, non_dropping:read(non_dropping:initial_cursor())))
assert(resumed[1] == 2 and resumed[3] == 4)
local probe = sm.data.window(sm.data.range(1, 4), { size = 2 })
local pc = probe:initial_cursor()
check.fails("unknown window source cursor field", function()
    probe:read({ version = 1, start = pc.start, extra = 1 })
end)
probe:close()
probe:close()
check.fails("window source is closed", function() probe:read(pc) end)
check.fails("size must be an exact integer", function() sm.data.window(sm.data.range(1, 4), { size = 0 }) end)
check.fails("stride must be an exact integer", function() sm.data.window(sm.data.range(1, 4), { size = 2, stride = 0 }) end)
check.fails("unknown window source option", function() sm.data.window(sm.data.range(1, 4), { size = 2, extra = 1 }) end)
check.fails("drop_last must be a boolean", function()
    sm.data.window(sm.data.range(1, 4), { size = 2, drop_last = 0 })
end)
check.fails("must implement fingerprint", function() sm.data.window({}, { size = 2 }) end)
print("PASS window source windows, stride, validation, and close")
