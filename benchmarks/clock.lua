-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")

ffi.cdef[[
    struct snowmoon_benchmark_timespec { long sec, nsec; };
    int clock_gettime(int clock, struct snowmoon_benchmark_timespec *time);
]]

local monotonic = assert(({ Linux = 1, OSX = 6 })[ffi.os], "expected Linux or macOS")
local clock = ffi.new("struct snowmoon_benchmark_timespec[1]")
local gettime = ffi.cast("int (*)(int, struct snowmoon_benchmark_timespec *)", ffi.C.clock_gettime)

return function()
    assert(gettime(monotonic, clock) == 0, "could not read the monotonic clock")
    return tonumber(clock[0].sec) * 1000 + tonumber(clock[0].nsec) / 1e6
end
