-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

assert(jit.version:match("^LuaJIT 2%.1%.") and require("ffi").abi("gc64"), "expected LuaJIT 2.1 with GC64")
local sm = require("snowmoon")
assert(type(sm) == "table")
sm.memory.empty_cache()
sm.memory.empty_cache()
local compiled = sm.jit(function(x)
    sm.memory.empty_cache()
    return x + 1
end)
local ok, reason = pcall(compiled, sm.tensor({ 1 }))
assert(not ok and reason:find("empty_cache is unavailable inside sm.jit", 1, true))

local device = require("snowmoon.core.device")
assert(device.normalize() == "cpu")
assert(device.normalize("cpu") == "cpu")
assert(device.normalize("cuda") == "cuda")
assert(not pcall(device.normalize, "gpu"))
assert(not pcall(device.normalize, false))

print("PASS LuaJIT GC64, public entry point, and device names")
