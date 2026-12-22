-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local compiler = require("snowmoon.backend.cuda.compiler")
local core_tensor = require("snowmoon.core.tensor")

local function tensor(values, shape)
    return sm.tensor(values, shape, { device = "cuda" })
end

local function expect(shape, values, kernel, forward)
    local metadata, enqueue = compiler.metadata, compiler.enqueue
    local kernels = type(kernel) == "table" and kernel or { kernel }
    local uploads, launches = 0, 0
    compiler.metadata = function(...)
        uploads = uploads + 1
        return metadata(...)
    end
    compiler.enqueue = function(name, ...)
        launches = launches + 1
        assert(name == kernels[launches], "unexpected reduction kernel")
        return enqueue(name, ...)
    end
    local ok, output = pcall(forward)
    compiler.metadata, compiler.enqueue = metadata, enqueue
    assert(ok, output)
    assert(launches == #kernels and uploads == (kernel and 0 or 1),
        "unexpected CUDA reduction launch path")
    check.tensor(output:to("cpu"), shape, values)
    return output
end

local matrix = tensor({ 99, 99, 99, 1, -2, 3, 4, 2, 4 }, { 3, 3 }):slice(1, 2, 3)
local contiguous, strided = "sm_reduce_contiguous_kernel", "sm_reduce_kernel"
expect({}, { 12 }, contiguous, function() return matrix:sum() end)
expect({ 1, 3 }, { 5, 0, 7 }, contiguous, function() return matrix:sum(1, true) end)
expect({ 2, 1 }, { 3, 4 }, contiguous, function() return matrix:max(2, true) end)

local empty = tensor({}, { 2, 0 })
expect({ 2, 1 }, { 0, 0 }, contiguous, function() return empty:sum(2, true) end)
local vector = tensor({ 2 ^ 30, 1, -2 ^ 30 })
expect({ 1 }, { 1 }, contiguous, function() return vector:sum(1, true) end)

local transposed = matrix:transpose(1, 2)
expect({ 3 }, { 5, 0, 7 }, nil, function() return transposed:sum(2) end)
local volume = tensor({ 1, -2, 3, 4 }, { 1, 2, 2 })
expect({ 1, 2 }, { 1, 4 }, strided, function() return volume:max(3) end)

local values = {}
for i = 1, 16 do values[i] = i end
local offset = tensor({ -1, unpack(values) }):slice(1, 2, 17)
local blocks = offset:reshape({ 2, 2, 2, 2 }):transpose(2, 4)
expect({ 2, 2, 2 }, { 6, 10, 8, 12, 22, 26, 24, 28 }, strided, function() return blocks:sum(4) end)
expect({ 2, 2, 1, 2 }, { 3, 7, 4, 8, 11, 15, 12, 16 }, strided, function() return blocks:max(3, true) end)
expect({ 1, 1, 1, 1 }, { 136 }, strided, function() return blocks:sum(nil, true) end)
expect({ 2, 1, 2, 1 }, { 0, 0, 0, 0 }, strided, function() return tensor({}, { 2, 0, 2, 1 }):sum(2, true) end)
expect({}, { 136 }, nil, function() return offset:reshape({ 2, 2, 2, 2, 1 }):sum() end)
check.gradient(function(x) return x:max(3, true) end, { blocks })
check.gradient(function(x) return x:sum(2) end, { blocks })

local alias = tensor({ 1, 2 }, { 1, 2, 1, 1 }):expand({ 2, 2, 3, 2 })
expect({ 1, 1, 1, 1 }, { 36 }, strided, function() return alias:sum(nil, true) end)

local function tiled_column_sum()
    local rows, columns = 643, 37
    local data, expected = {}, {}
    for row = 0, rows do
        for col = 1, columns do data[#data + 1] = row * col / 1024 end
    end
    for col = 1, columns do expected[col] = rows * (rows + 1) / 2 * col / 1024 end
    local input = tensor(data, { rows + 1, columns }):slice(1, 2, rows + 1):requires_grad_()
    local kernels = { "sm_column_sum_partials", "sm_column_sum_finish" }
    expect({ columns }, expected, kernels, function() return input:sum(1) end)
    local result = expect({ 1, columns }, expected, kernels, function() return input:sum(1, true) end)
    local seed = {}
    for col = 1, columns do seed[col] = col / 16 end
    result:backward(tensor(seed, { 1, columns }))
    assert(input.grad:get(1, 1) == seed[1] and input.grad:get(rows, columns) == seed[columns])
    sm.no_grad(function() input:set_(math.huge, 1, 1):set_(-math.huge, rows, 1) end)
    local nonfinite = input:sum(1):get(1)
    assert(nonfinite ~= nonfinite, "sum of opposite infinities must propagate NaN")
end

tiled_column_sum()

local function parallel_full_sum()
    local height, width, channels = 31, 29, 7
    local count = height * width * channels
    local values = { -1024 }
    for i = 1, count do values[i + 1] = i % 2 == 0 and -1 or 2 end
    local input = tensor(values):slice(1, 2, count + 1):reshape({ 1, height, width, channels }):requires_grad_()
    local expected = 2 * math.ceil(count / 2) - math.floor(count / 2)
    local kernels = { "sm_sum_all_partials", "sm_sum_all_finish" }
    expect({}, { expected }, kernels, function() return input:sum() end)
    local total = expect({ 1, 1, 1, 1 }, { expected }, kernels, function() return input:sum(nil, true) end)
    total:backward(tensor({ 2 }, { 1, 1, 1, 1 }))
    assert(input.grad:get(1, 1, 1, 1) == 2 and input.grad:get(1, height, width, channels) == 2)
    sm.no_grad(function() input:set_(math.huge, 1, 1, 1, 1):set_(-math.huge, 1, height, width, channels) end)
    local nonfinite = input:sum():get()
    assert(nonfinite ~= nonfinite, "full sum of opposite infinities must propagate NaN")
end

parallel_full_sum()

local function reuse_reduction_input()
    local width = 257
    local shape = { 2, 1, 1, width }
    local data = {}
    for i = 1, 2 * width do data[i] = i end
    local writer = tensor(data, shape)
    sm.memory.scope(function() end)
    sm.memory.empty_cache()
    local function queue()
        local input = tensor(data, shape)
        return input:slice(1, 2, 2):sum(4), tostring(core_tensor.state(input).buffer.data)
    end
    local sum, address = queue()
    sm.memory.scope(function() end)
    local replacement = writer + 100
    assert(tostring(core_tensor.state(replacement).buffer.data) == address, "queued reduction input was not reused")
    check.tensor(sum:to("cpu"), { 1, 1, 1 }, { width * (3 * width + 1) / 2 })
    assert(replacement:get(1, 1, 1, 1) == 101)
end

reuse_reduction_input()
print("PASS CUDA reductions with parallel full sums, tiled column sums, offsets, broadcast views, gradients, and fallback")
