local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local fused = require("snowmoon.backend.cuda.fused")

local nvrtc = ffi.load("libnvrtc.so.12")
local ptx = ffi.string(compiler.compile(nvrtc))
for _, name in ipairs({ "sm_pointwise_kernel", "sm_reduce_kernel", "sm_cast_kernel", "sm_softmax_kernel", "sm_scatter_kernel",
                        "sm_matmul_kernel" }) do
    assert(ptx:find(".entry " .. name, 1, true), "NVRTC did not compile " .. name)
end
local source = fused.source({
    { name = "mul", operands = { { input = 1 }, { input = 2 } } },
    { name = "where", operands = { { input = 3 }, { step = 1 }, { input = 4 } } },
    { name = "tanh", operands = { { step = 2 } } },
}, 4)
local specialized = ffi.string(compiler.compile(nvrtc, source))
assert(specialized:find(".entry sm_fused_pointwise_kernel", 1, true), "NVRTC did not compile fused pointwise kernel")
print("PASS NVRTC compiled the base and specialized pointwise kernels for compute_80")
