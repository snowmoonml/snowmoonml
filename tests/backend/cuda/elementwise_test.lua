-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local compiler = require("snowmoon.backend.cuda.compiler")
local core_tensor = require("snowmoon.core.tensor")

local function tensor(values, shape)
    return sm.tensor(values, shape, { device = "cuda" })
end

local function expect(shape, values, uploads, forward)
    local metadata, count = compiler.metadata, 0
    compiler.metadata = function(...)
        count = count + 1
        return metadata(...)
    end
    local ok, output = pcall(forward)
    compiler.metadata = metadata
    assert(ok, output)
    assert(count == uploads, "unexpected pointwise metadata upload count")
    check.tensor(output:to("cpu"), shape, values)
end

local scalar = tensor({ 3 }, {})
expect({}, { 5 }, 0, function() return scalar + 2 end)

local vector = tensor({ 90, 2, 80, 4, 70, 6 }):slice(1, 2, 6, 2)
expect({ 3 }, { 6, 12, 18 }, 0, function() return vector * scalar end)

local matrix = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }):transpose(1, 2)
local condition = tensor({ 1, 0, 1 }, { 3, 1 })
local row = tensor({ 100, 200 })
expect({ 3, 2 }, { 1, 4, 100, 200, 3, 6 }, 0, function() return sm.where(condition, matrix, row) end)

local empty = tensor({}, { 0, 2 })
expect({ 0, 2 }, {}, 0, function() return empty + row end)

local volume = tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 1, 2 }):slice(1, 2, 3)
expect({ 2, 1, 2 }, { 103, 204, 105, 206 }, 0, function() return volume + row end)

local values = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 2, 1, 2 }):transpose(1, 2)
local mask = condition:slice(1, 1, 2):reshape({ 1, 2, 1, 1 })
expect({ 2, 2, 1, 2 }, { 1, 2, 100, 200, 3, 4, 100, 200 }, 0, function()
    return sm.where(mask, values, row)
end)
local rank_five = volume:reshape({ 1, 2, 1, 1, 2 })
expect({ 1, 2, 1, 1, 2 }, { 103, 204, 105, 206 }, 0, function() return rank_five + row end)

local enqueue, launches = compiler.enqueue, {}
compiler.enqueue = function(name, ...)
    if name:find("pointwise_kernel", 1, true) then launches[#launches + 1] = name end
    return enqueue(name, ...)
end
local routed, problem = pcall(function()
    local dense = volume:reshape({ 2, 2 })
    expect({ 2, 2 }, { 9, 12, 15, 18 }, 0, function() return dense * 3 end)
    expect({ 2, 2 }, { 103, 204, 105, 206 }, 0, function() return dense + row end)
    expect({ 2, 1, 2 }, { 6, 8, 10, 12 }, 0, function() return volume + volume end)
    local rank_four = volume:reshape({ 1, 2, 1, 2 })
    expect({ 1, 2, 1, 2 }, { 0, 4, 5, 6 }, 0, function() return sm.where(rank_four:le(3), 0, rank_four) end)
    local shape = { 1, 2, 1, 1, 2 }
    expect(shape, { 6, 8, 10, 12 }, 0, function() return rank_five + rank_five end)
    expect(shape, { -3, -4, 5, 6 }, 0, function() return sm.where(rank_five:lt(5), -rank_five, rank_five) end)
    expect(shape, { 103, 204, 105, 206 }, 0, function() return rank_five + row end)
    assert(table.concat(launches, " ") == table.concat({
        "sm_flat_pointwise_kernel", "sm_matrix_pointwise_kernel", "sm_flat_pointwise_kernel",
        "sm_flat_pointwise_kernel", "sm_flat_pointwise_kernel", "sm_flat_pointwise_kernel",
        "sm_flat_pointwise_kernel", "sm_flat_pointwise_kernel", "sm_flat_pointwise_kernel", "sm_pointwise_kernel",
    }, " "), "CUDA pointwise dispatch did not match the input strides")
end)
compiler.enqueue = enqueue
assert(routed, problem)

local packed = tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }, { 2, 1, 3, 1, 2 }):requires_grad_()
local query, key, value = packed:select(3, 1), packed:select(3, 2), packed:select(3, 3)
local loss = query:sum() + key:sum() * 2 + value:sum() * 3
loss:backward()
check.tensor(packed.grad:to("cpu"), { 2, 1, 3, 1, 2 }, { 1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3 })

for _, rank in ipairs({ 8, 9 }) do
    local shape = { 2, 2 }
    for axis = 3, rank do shape[axis] = 1 end
    local transposed = matrix:slice(1, 1, 2):to("cuda"):reshape(shape):transpose(1, 2)
    expect(shape, { 2, 4, 0, 0 }, rank == 9 and 2 or 0, function()
        return sm.where(transposed:le(2), transposed * 2, 0)
    end)
end

local broadcast = tensor({ 1, 2 }, { 1, 2, 1, 1 }):requires_grad_()
local weights = tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 2, 1, 2 })
local weighted = broadcast * weights
weighted:backward(tensor({ 1, 1, 1, 1, 1, 1, 1, 1 }, { 2, 2, 1, 2 }))
check.tensor(broadcast.grad:to("cpu"), { 1, 2, 1, 1 }, { 14, 22 })

print("PASS CUDA pointwise metadata for scalars, strided vectors, broadcast matrices, and higher ranks")

local function address(value)
    return tostring(core_tensor.state(value).buffer.data)
end

local function reuse_queued_storage(higher_rank)
    local width = 257
    local shape = { 2, width }
    local values = {}
    for index = 1, 2 * width do values[index] = index end
    local writer = tensor(values, shape)
    if higher_rank then writer = writer:reshape({ 1, 1, 1, 2, width }) end
    sm.memory.scope(function() end)
    sm.memory.empty_cache()

    local function queue()
        local base = tensor(values, shape)
        local view = base:slice(1, 2, 2):slice(2, 2, 256, 2)
        if higher_rank then view = view:expand({ 1, 1, 1, 1, 128 }) end
        return (view + 3) * 2, address(base)
    end
    local result, old_address = queue()
    sm.memory.scope(function() end)
    local replacement = writer + 100
    assert(address(replacement) == old_address, "the queued input allocation was not reused")
    if higher_rank then
        result = result:reshape({ 1, 128 })
        replacement = replacement:reshape(shape)
    end

    local expected = {}
    for index = 1, 128 do expected[index] = (width + 2 * index + 3) * 2 end
    check.tensor(result:to("cpu"), { 1, 128 }, expected)
    assert(replacement:get(1, 1) == 101 and replacement:get(2, width) == 614)

    local snapshot = replacement + 1
    replacement:set_(-1, 1, 1)
    assert(snapshot:get(1, 1) == 102 and replacement:get(1, 1) == -1)

    local survivor = snapshot - 1
    snapshot = nil
    sm.memory.scope(function() end)
    sm.memory.empty_cache()
    assert(survivor:get(1, 1) == 101 and survivor:get(2, width) == 614)
end

reuse_queued_storage()
reuse_queued_storage(true)
print("PASS CUDA queued pointwise work survives view collection, allocation reuse, and cache trimming")
