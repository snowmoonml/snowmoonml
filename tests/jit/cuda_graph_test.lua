-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
if device == "cpu" then
    check.fails("must be a CUDA tensor", function() sm.cuda.graph(function(x) return x end, { sm.ones({ 2 }) }) end)
    print("PASS CUDA graph rejects CPU examples before loading CUDA")
    return
end

local options = { device = device }
local input = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, options)
local alternate = sm.tensor({ 6, 2, -1, 3, 4, 1 }, { 3, 2 }, options):transpose(1, 2)
local constant = sm.tensor({ 1, 2, 3 }, nil, options)
local traces = 0
local function region(x)
    local value = (x * 2 + constant):sum(2, true)
    return (x + value):transpose(1, 2), value
end
local graph = sm.cuda.graph(function(x)
    traces = traces + 1
    return region(x)
end, { input })
assert(graph:node_count() >= 3 and traces == 1)

local function close(a, b)
    assert((a - b):abs():max():get() == 0)
end
local first, first_sum = graph:replay(input)
local expected, expected_sum = region(input)
local original = expected
close(first, expected)
close(first_sum, expected_sum)
local second, second_sum = graph:replay(alternate)
local alt_expected, alt_sum = region(alternate)
close(second, alt_expected)
close(second_sum, alt_sum)
close(first, expected)
close(first_sum, expected_sum)
assert(traces == 1)

constant:set_(7, 1)
local out = sm.zeros({ 3, 2 }, options)
local sum_out = sm.zeros({ 2, 1 }, options)
assert(graph:replay_into({ out, sum_out }, input) == out)
expected, expected_sum = region(input)
close(out, expected)
close(sum_out, expected_sum)

check.fails("input count", function() graph:replay() end)
check.fails("shape or dtype", function() graph:replay(input:cast("bfloat16")) end)
check.fails("shape or dtype", function() graph:replay_into({ out, out }, input) end)
check.fails("tracks gradients", function() graph:replay(input:clone():requires_grad_()) end)
graph:close()
graph:close()
check.fails("closed", function() graph:replay(input) end)
close(first, original)

check.fails("does not support operator matmul", function()
    sm.cuda.graph(function(x) return x:matmul(x:transpose(1, 2)) end, { input })
end)
check.fails("reading tensor values", function()
    sm.cuda.graph(function(x) return x + x:get(1, 1) end, { input })
end)
local fused = sm.cuda.graph(function(x) return ((x + 1) * 2 - 1):abs() end, { input })
assert(fused:node_count() == 1)
collectgarbage("collect")
collectgarbage("collect")
close(fused:replay(alternate), ((alternate + 1) * 2 - 1):abs())
local reuse = { sm.zeros({ 2, 3 }, options) }
local allocated = sm.memory.stats().allocated_bytes
for _ = 1, 12 do fused:replay_into(reuse, input) end
assert(sm.memory.stats().allocated_bytes <= allocated, "contiguous replay_into allocated device buffers")
fused:close()

local leaf = constant:clone():requires_grad_()
local returns_constant = sm.cuda.graph(function(x) return x * 2, leaf end, { input })
local _, snapshot = returns_constant:replay(input)
assert(not snapshot:requires_grad())
returns_constant:close()
close(snapshot, leaf)

local weights = sm.tensor({ 1, -2, 3, -1, 2, -3 }, { 2, 3 }, options)
local packed = sm.nn.quantize_linear(weights, { bits = 4 })
local inference = sm.cuda.graph(function(x) return sm.nn.silu(packed(x)) end, { input })
local actual = inference:replay(alternate)
local reference = sm.nn.silu(packed(alternate))
assert((actual - reference):abs():max():get() < 1e-6)
inference:close()

do
    local image_values = {}
    for index = 1, 16 do image_values[index] = index / 7 end
    local image = sm.tensor(image_values, { 1, 4, 4, 1 }, options)
    local pooled = sm.cuda.graph(function(input)
        return sm.nn.functional.max_pool2d(input, 2), sm.nn.functional.avg_pool2d(input, 2),
            sm.nn.functional.adaptive_avg_pool2d(input, { 2, 2 })
    end, { image })
    local max_out, avg_out, adaptive_out = pooled:replay(image)
    close(max_out, sm.nn.functional.max_pool2d(image, 2))
    close(avg_out, sm.nn.functional.avg_pool2d(image, 2))
    close(adaptive_out, sm.nn.functional.adaptive_avg_pool2d(image, { 2, 2 }))
    pooled:close()
    local volume_values = {}
    for index = 1, 64 do volume_values[index] = index / 9 end
    local volume = sm.tensor(volume_values, { 1, 4, 4, 4, 1 }, options)
    local volume_pooled = sm.cuda.graph(function(input)
        return sm.nn.functional.max_pool3d(input, 2), sm.nn.functional.avg_pool3d(input, 2),
            sm.nn.functional.adaptive_avg_pool3d(input, { 2, 2, 2 })
    end, { volume })
    local max3, avg3, adaptive3 = volume_pooled:replay(volume)
    close(max3, sm.nn.functional.max_pool3d(volume, 2))
    close(avg3, sm.nn.functional.avg_pool3d(volume, 2))
    close(adaptive3, sm.nn.functional.adaptive_avg_pool3d(volume, { 2, 2, 2 }))
    volume_pooled:close()
end

do
    local volume_values = {}
    for index = 1, 64 do volume_values[index] = index / 9 end
    local volume = sm.tensor(volume_values, { 1, 4, 4, 4, 1 }, options)
    local unfold_graph = sm.cuda.graph(function(input)
        return sm.nn.functional.unfold3d(input, 2)
    end, { volume })
    local unfolded = unfold_graph:replay(volume)
    close(unfolded, sm.nn.functional.unfold3d(volume, 2))
    unfold_graph:close()
    local patches = sm.cuda.graph(function(input)
        return sm.nn.functional.fold3d(input, { 4, 4, 4 }, 2)
    end, { unfolded })
    local folded = patches:replay(unfolded)
    close(folded, sm.nn.functional.fold3d(unfolded, { 4, 4, 4 }, 2))
    patches:close()
end

local empty = sm.zeros({ 0 }, options)local empty = sm.zeros({ 0 }, options)local empty = sm.zeros({ 0 }, options)
local no_kernels = sm.cuda.graph(function(x) return x + 1 end, { empty })
assert(no_kernels:node_count() == 0 and no_kernels:replay(empty):numel() == 0)
no_kernels:close()

print("PASS CUDA graph native capture, alternating layouts, live constants, independent outputs, memory reuse, and errors")
