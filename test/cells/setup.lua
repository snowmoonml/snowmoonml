assert(jit and jit.version:match("^LuaJIT"))
local ffi = require("ffi")
assert(ffi.sizeof("double") == 8)
value = 42
