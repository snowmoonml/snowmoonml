assert(jit.version:match("^LuaJIT 2%.1%.") and require("ffi").abi("gc64"), "expected LuaJIT 2.1 with GC64")
assert(type(require("snowmoon")) == "table")

local device = require("snowmoon.core.device")
assert(device.normalize() == "cpu")
assert(device.normalize("cpu") == "cpu")
assert(device.normalize("cuda") == "cuda")
assert(not pcall(device.normalize, "gpu"))
assert(not pcall(device.normalize, false))

print("PASS LuaJIT GC64, public entry point, and device names")
