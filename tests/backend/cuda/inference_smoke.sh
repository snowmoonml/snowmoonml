#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0
set -eu

runner=${1:?pass the path to the Snowmoon LuaJIT binary}
"$runner" -e 'assert(require("ffi").abi("gc64"), "Snowmoon requires GC64")'
timeout 90s "$runner" -e '
    local sm = require("snowmoon")
    assert(require("snowmoon.backend.cuda.matmul").supports_fast_bfloat16())
    local a = sm.ones({ 32, 32 }, { device = "cuda", dtype = "bfloat16" })
    assert(sm.matmul_precision("bfloat16", sm.matmul, a, a):get(1, 1) == 32)
'
timeout 90s "$runner" -e 'require("tests.nn.rms_norm_test")("cuda"); require("tests.nn.scaled_dot_product_attention_test")("cuda")'
timeout 90s "$runner" tests/ops/argmax_test.lua cuda
timeout 90s "$runner" tests/nn/kv_cache_test.lua cuda
SMOLLM_DIRECT_BF16_GEMM=1 SMOLLM_FAST_GATE=1 timeout 90s "$runner" tests/backend/cuda/inference_fusions_test.lua
