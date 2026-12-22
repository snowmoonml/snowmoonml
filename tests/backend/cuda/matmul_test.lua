-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local core_tensor = require("snowmoon.core.tensor")
local runtime = require("snowmoon.backend.cuda.runtime")

local function tensor(values, shape)
    return sm.tensor(values, shape, { device = "cuda" })
end

local function address(value)
    return tostring(core_tensor.state(value).buffer.data)
end

local function batched_matmul(left, right)
    local api = runtime.load()
    local library, waits = api.cudart, 0
    api.cudart = setmetatable({
        cudaDeviceSynchronize = function()
            waits = waits + 1
            return library.cudaDeviceSynchronize()
        end,
    }, { __index = function(_, name) return library[name] end })
    local ok, result = pcall(sm.matmul, left, right)
    api.cudart = library
    assert(ok, result)
    assert(waits == 0, "a successful cuBLAS call triggered a device wait")
    return result
end

local function reuse_gemm_input()
    local size = 17
    local identity, values, expected = {}, {}, {}
    for i = 1, size * size do identity[i] = (i - 1) % (size + 1) == 0 and 1 or 0 end
    for i = 1, 2 * size * size do values[i], expected[i] = i, i + 1 end

    local right = tensor(identity, { size, size })
    local writer = tensor(values, { 2 * size, size })
    sm.memory.scope(function() end)
    sm.memory.empty_cache()

    local function queue()
        local left = tensor(values, { 2, size, size })
        return batched_matmul(left, right), address(left)
    end
    local product, input_address = queue()
    sm.memory.scope(function() end)
    local replacement = writer + 100
    assert(address(replacement) == input_address, "the cuBLAS input allocation was not reused")
    local result = product:reshape({ 2 * size, size }) + 1
    check.tensor(result:to("cpu"), { 2 * size, size }, expected)
    assert(replacement:get(1, 1) == 101)
end

reuse_gemm_input()

local function check_strided_groups(padded)
    local shape = { 2, 3, 2, 2 }
    local values, weights, expected = {}, {}, {}
    local batches = padded and 12 or 6
    for i = 1, batches * 4 do values[i] = i end
    for batch = 1, 6 do
        local base = padded and batch > 3 and 12 or 0
        for index = 1, 4 do
            local delta = (index - 1) % 3 == 0 and batch or 0
            local item = (batch - 1) * 4 + index
            weights[item] = delta
            expected[item] = batch * values[item + base]
        end
    end
    local left = padded and tensor(values, { 4, 3, 2, 2 }):slice(1, 1, 3, 2) or tensor(values, shape)
    local right = tensor(weights, shape):transpose(3, 4)
    local api = runtime.load()
    local library, groups = api.cublas, {}
    api.cublas = setmetatable({
        cublasSgemmStridedBatched = function(...)
            groups[#groups + 1] = select("#", ...) == 18 and select(18, ...)
            return library.cublasSgemmStridedBatched(...)
        end,
    }, { __index = function(_, name) return library[name] end })
    local ok, result = pcall(batched_matmul, left, right)
    api.cublas = library
    assert(ok, result)
    local count, size = padded and 2 or 1, padded and 3 or 6
    assert(#groups == count, "unexpected number of cuBLAS calls for strided batches")
    for _, group in ipairs(groups) do assert(group == size, "unexpected cuBLAS batch size") end
    check.tensor(result:to("cpu"), shape, expected)
end

check_strided_groups(false)
check_strided_groups(true)
print("PASS CUDA batched cuBLAS submission and ordered input allocation reuse")

local fast_matmul = require("snowmoon.backend.cuda.matmul")
if not fast_matmul.supports_fast_bfloat16() then
    check.fails("CUDA compute capability 8.0 or newer", function()
        fast_matmul.with_fast_bfloat16(function() end)
    end)
    print("PASS CUDA BF16 training scope rejects devices without native BF16 support")
else
    local width = 16
    local shape = { 2, width, width }
    local identity, values, seed_values = {}, {}, {}
    for i = 1, 2 * width * width do
        identity[i] = ((i - 1) % (width * width)) % (width + 1) == 0 and 1 or 0
        values[i], seed_values[i] = (i % 11) / 8, (i % 13) / 8
    end
    local a, b = tensor(values, shape):requires_grad_(), tensor(identity, shape)
    local seed = tensor(seed_values, shape)
    local api = runtime.load()
    local library, batched, single, decline = api.cublas, 0, 0, false
    api.cublas = setmetatable({
        cublasGemmStridedBatchedEx = function(...)
            assert(select(22, ...) == 75, "unexpected batched cuBLAS compute precision")
            batched = batched + 1
            if decline then return 15 end
            return library.cublasGemmStridedBatchedEx(...)
        end,
        cublasGemmEx = function(...)
            assert(select(18, ...) == 75, "unexpected cuBLAS compute precision")
            single = single + 1
            return library.cublasGemmEx(...)
        end,
    }, { __index = function(_, name) return library[name] end })
    local ok, problem = pcall(function()
        local from_other_thread = coroutine.wrap(function() return sm.matmul(a, b) end)
        local result = fast_matmul.with_fast_bfloat16(function()
            from_other_thread()
            assert(batched == 0, "BF16 precision scope leaked to another coroutine")
            local output = sm.matmul(a, b)
            output:backward(seed)
            fast_matmul.with_fast_bfloat16(function() return a:select(1, 1):matmul(b:select(1, 1)) end)
            return output
        end)
        assert(batched == 2 and single == 1, "expected BF16 GEMMs in forward and backward")
        assert(result:dtype() == "float32" and a.grad:dtype() == "float32")
        check.tensor(result:to("cpu"), shape, values)
        check.tensor(a.grad:to("cpu"), shape, seed_values)

        check.fails("scope error", function() fast_matmul.with_fast_bfloat16(function() error("scope error") end) end)
        check.tensor(sm.matmul(a, b):to("cpu"), shape, values)
        assert(batched == 2, "BF16 precision scope survived an error")
        decline = true
        check.tensor(fast_matmul.with_fast_bfloat16(sm.matmul, a, b):to("cpu"), shape, values)
        assert(batched == 3, "unsupported BF16 GEMM should fall back to FP32")
    end)
    api.cublas = library
    assert(ok, problem)
    print("PASS CUDA BF16 compute routing, FP32 gradients, scope restoration, and FP32 fallback")
end
