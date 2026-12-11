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
