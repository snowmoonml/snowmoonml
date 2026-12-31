-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local tensor = require("snowmoon.core.tensor")
local softmax = require("snowmoon.backend.cuda.softmax")
local rms_norm = require("snowmoon.nn.rms_norm")
local packed_gate = require("benchmarks.inference.kernels.bf16_packed_gate")
local projection = require("benchmarks.inference.kernels.bf16_projection")
local pairwise = require("benchmarks.inference.kernels.bf16_pairwise")

local function verify_gate(value, width)
    local gate = value:slice(3, 1, width)
    local up = value:slice(3, width + 1, width * 2)
    local expected = (sm.nn.silu(gate):cast("float32") * up:cast("float32")):cast("bfloat16"):to("cpu")
    local actual = assert(packed_gate(value)):to("cpu")
    local a, b = tensor.state(actual).buffer.data, tensor.state(expected).buffer.data
    local function nan(bits) return bits % 32768 > 32640 end
    for i = 0, actual:numel() - 1 do
        assert(a[i] == b[i] or (nan(a[i]) and nan(b[i])), "packed gate mismatch at " .. i)
    end
end

local function inputs(shape, seed)
    return (sm.rand(shape, sm.random.key(seed), { device = "cuda" }) * 2 - 1):cast("bfloat16")
end

local function verify_pairwise()
    for _, shape in ipairs({ { 1, 3, 5 }, { 1, 256, 4096 } }) do
        local a = inputs(shape, 53)
        local b = inputs(shape, 55)
        local weights = inputs({ shape[3] }, 57)
        local wide = a:cast("float32")
        local added = (wide + b:cast("float32")):cast("bfloat16"):cast("float32")
        local scaled = (wide * weights:cast("float32")):cast("bfloat16"):cast("float32")
        assert(assert(pairwise(a, b, false)):cast("float32"):eq(added):all():get(), "BF16 residual addition drift")
        assert(assert(pairwise(a, weights, true)):cast("float32"):eq(scaled):all():get(), "BF16 weight scaling drift")
        assert(pairwise(a, inputs({ 1, 1, shape[3] }, 59), false) == nil,
            "an unsupported broadcast must use the existing fallback")
    end
    print("PASS packed BF16 additions and trailing-weight products")
end

local function verify_cached_softmax()
    for _, keys in ipairs({ 511, 512, 2049, 8192, 8193 }) do
        local scores = (sm.rand({ 4, keys }, sm.random.key(keys), { device = "cuda" }) * 30) - 15
        scores:set_(math.huge, 2, 1)
        scores:set_(0 / 0, 3, 1)
        scores:slice(1, 4, 4):copy_(sm.full({ 1, keys }, -math.huge, { device = "cuda" }))
        local function normalize(offset)
            local scratch = scores:clone()
            local weights = tensor.empty(scores:shape(), "cuda", "bfloat16")
            softmax.normalize_cached_causal_scratch(tensor.state(scratch), keys, 1, offset,
                math.sqrt(128), tensor.state(weights))
            return weights:to("cpu")
        end
        -- An offset past the final key keeps every column visible and selects the generic kernel.
        local expected, actual = normalize(keys), normalize(keys - 1)
        local a, b = tensor.state(expected).buffer.data, tensor.state(actual).buffer.data
        for i = 0, actual:numel() - 1 do
            assert(a[i] == b[i], ("BF16 cached softmax differs at %d keys, element %d"):format(keys, i))
        end
    end
    print("PASS BF16 cached decode softmax preserves finite and nonfinite output bits")
end

sm.no_grad(function()
    sm.matmul_precision("bfloat16", function()
        verify_pairwise()
        verify_cached_softmax()
        for _, rows in ipairs({ 1, 4 }) do
            local x = inputs({ 1, rows, 4096 }, 71 + rows)
            local weight = inputs({ 4096 }, 79)
            local expected = assert(pairwise(sm.nn.rms_norm(x, { epsilon = 1e-5 }), weight, true)):to("cpu")
            local actual = assert(rms_norm.bf16_round_weight(x, weight, 1e-5)):to("cpu")
            local a, b = tensor.state(actual).buffer.data, tensor.state(expected).buffer.data
            for i = 0, actual:numel() - 1 do assert(a[i] == b[i], "fused BF16 RMSNorm mismatch at " .. i) end
        end
        assert(not rms_norm.bf16_round_weight(inputs({ 1, 5, 4096 }, 85), inputs({ 4096 }, 83), 1e-5),
            "large batches must retain the existing BF16 normalization path")
        print("PASS fused BF16 RMSNorm preserves intermediate rounding")
        local exhaustive = sm.zeros({ 1, 1, 131072 }, { dtype = "bfloat16" })
        local data = tensor.state(exhaustive).buffer.data
        for i = 0, 65535 do data[i], data[65536 + i] = i, 0x3f80 end
        verify_gate(exhaustive:to("cuda"), 65536)
        verify_gate(inputs({ 2, 3, 28672 }, 17), 14336)
        print("PASS packed BF16 gate on every input bit pattern and a batched strided split")
        for _, rows in ipairs({ 1, 17, 256 }) do
            local input, weight = inputs({ 1, rows, 128 }, 3), inputs({ 256, 128 }, 5):transpose(1, 2)
            local expected = input:matmul(weight):cast("bfloat16"):cast("float32")
            local actual = assert(projection(input, weight)):cast("float32")
            local relative = (actual - expected):square():sum():sqrt():get() / expected:square():sum():sqrt():get()
            assert(relative < 0.005, "BF16 GEMM output relative error exceeds the bound: " .. relative)
        end
        print("PASS direct BF16 projection with one row and two multi-row layouts")
    end)
end)
