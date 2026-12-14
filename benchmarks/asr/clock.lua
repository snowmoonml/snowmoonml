local ffi = require("ffi")

ffi.cdef[[
    struct snowmoon_asr_timespec { long sec, nsec; };
    int clock_gettime(int clock, struct snowmoon_asr_timespec *time);
]]

local monotonic = assert(({ Linux = 1, OSX = 6 })[ffi.os], "expected Linux or macOS")
local clock = ffi.new("struct snowmoon_asr_timespec[1]")

return function()
    assert(ffi.C.clock_gettime(monotonic, clock) == 0, "could not read the monotonic clock")
    return tonumber(clock[0].sec) * 1000 + tonumber(clock[0].nsec) / 1e6
end
