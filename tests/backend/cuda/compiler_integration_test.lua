-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local fused = require("snowmoon.backend.cuda.fused")

local found, nvrtc = pcall(ffi.load, "libnvrtc.so.13")
if not found then nvrtc = ffi.load("libnvrtc.so.12") end
local source = fused.source({
    { name = "mul", operands = { { input = 1 }, { input = 2 } } },
    { name = "where", operands = { { input = 3 }, { step = 1 }, { input = 4 } } },
    { name = "tanh", operands = { { step = 2 } } },
}, 4)
local architectures = { 75, 86, 89 }
if compiler.target(nvrtc, 107) == 107 then architectures[#architectures + 1] = 107 end
for _, architecture in ipairs(architectures) do
    assert(compiler.target(nvrtc, architecture) == architecture)
    local ptx = ffi.string(compiler.compile(nvrtc, architecture))
    assert(ptx:match("%.target%s+sm_(%d+)") == tostring(architecture), "wrong PTX target")
    for _, name in ipairs({ "sm_pointwise_kernel", "sm_reduce_kernel", "sm_mean_kernel", "sm_extreme_kernel",
        "sm_statistics_kernel", "sm_cumsum_kernel", "sm_fold2d_kernel",
        "sm_mul_sum_kernel", "sm_copy_kernel", "sm_add_gradient_slice", "sm_softmax_kernel",
                            "sm_matmul_kernel", "sm_indexed_read_kernel", "sm_indexed_add_kernel",
                            "sm_gather_kernel", "sm_scatter_kernel", "sm_scatter_add_kernel", "sm_concat_copy_kernel",
                            "sm_rand_kernel", "sm_randn_kernel", "sm_randint_kernel", "sm_bernoulli_kernel", "sm_categorical_kernel",
                            "sm_embedding_group_kernel", "sm_embedding_order_kernel", "sm_embedding_gradient_kernel",
                            "sm_embedding_small_gradient_kernel" }) do
        assert(ptx:find(".entry " .. name, 1, true), "NVRTC did not compile " .. name)
    end
    local specialized = ffi.string(compiler.compile(nvrtc, architecture, source))
    assert(specialized:match("%.target%s+sm_(%d+)") == tostring(architecture), "wrong fused PTX target")
    assert(specialized:find(".entry sm_fused_pointwise_kernel", 1, true), "NVRTC did not compile fused pointwise kernel")
end
print("PASS NVRTC base and fused kernels for compute targets " .. table.concat(architectures, ", "))
