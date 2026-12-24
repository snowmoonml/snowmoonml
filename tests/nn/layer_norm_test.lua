-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local memory = require("snowmoon.core.memory")
local tape = require("snowmoon.autograd.tape")

local function compare_with_cpu(width, offset)
    local values, seed = {}, {}
    for i = 1, 3 * width do values[i] = (offset or 0) + ((i * 17) % 29 - 14) / 8 end
    for i = 1, 2 * width do seed[i] = ((i * 11) % 19 - 9) / 4 end

    local function run(device)
        local layer = sm.nn.LayerNorm(width, 1e-3, device)
        sm.no_grad(function()
            layer.weight:mul_(1.5)
            layer.bias:add_(0.25)
        end)
        local input = sm.tensor(values, { 3, width }, { device = device }):slice(1, 2, 3):requires_grad_()
        local output = layer(input)
        output:backward(sm.tensor(seed, { width, 2 }, { device = device }):transpose(1, 2))
        return { output:to("cpu"), input.grad:to("cpu"), layer.weight.grad:to("cpu"), layer.bias.grad:to("cpu") }
    end

    local cpu, cuda = run("cpu"), run("cuda")
    for i, expected in ipairs(cpu) do
        assert((cuda[i] - expected):abs():max():get() <= 3e-6,
            ("LayerNorm width %d CPU/CUDA mismatch in output or gradient %d"):format(width, i))
    end
end

local function check_recomputed_rows()
    local width, rows = 384, 2
    local values, seeds = {}, {}
    for i = 1, (rows + 1) * width do values[i] = 2^18 + ((i * 17) % 29 - 14) / 8 end
    for i = 1, rows * width do seeds[i] = ((i * 11) % 19 - 9) / 4 end
    local gradient = sm.tensor(seeds, { width, rows }, { device = "cuda" }):transpose(1, 2)

    local function run(single_use)
        local layer = sm.nn.LayerNorm(width, 1e-3, "cuda", false)
        local source = sm.tensor(values, { rows + 1, width }, { device = "cuda" })
        local input = source:slice(1, 2, rows + 1):requires_grad_()
        local function evaluate()
            memory.collect()
            local before = sm.memory.stats().requested_bytes
            local result = layer(input)
            memory.collect()
            local retained = sm.memory.stats().requested_bytes - before
            result:backward(gradient)
            return { result, input.grad, layer.weight.grad }, retained
        end
        if single_use then return tape.single_use({ input, layer.weight }, evaluate) end
        return evaluate()
    end

    local expected, snapshot_bytes = run(false)
    local actual, row_bytes = run(true)
    assert(snapshot_bytes - row_bytes == rows * (width - 1) * 4, "LayerNorm must retain two floats per row")
    for i, value in ipairs(expected) do assert((value - actual[i]):abs():max():get() == 0) end

    local source = sm.tensor(values, { rows + 1, width }, { device = "cuda" })
    local input = source:slice(1, 2, rows + 1):requires_grad_()
    local layer = sm.nn.LayerNorm(width, 1e-3, "cuda", false)
    local retained = layer(input)
    tape.single_use({ input, layer.weight }, function()
        local result = layer(input)
        sm.no_grad(source.set_, source, 0, 2, 1)
        check.fails("layer_norm_recompute_rows saved input 1 was modified in place", function()
            result:backward(gradient)
        end)
    end)
    retained:backward(gradient)
    assert((expected[2] - input.grad):abs():max():get() == 0)
end

return function(device)
    local norm = sm.nn.LayerNorm(2, 1e-5, device)
    local input = sm.tensor({ 1, 3, 2, 2 }, { 2, 2 }, { device = device })
    local expected = 1 / math.sqrt(1 + 1e-5)
    local output = norm(input)
    check.tensor(output:to("cpu"), { 2, 2 }, { -expected, expected, 0, 0 }, 1e-6)
    output:sum():backward()
    check.tensor(norm.weight.grad:to("cpu"), { 2 }, { -expected, expected }, 1e-6)
    check.tensor(norm.bias.grad:to("cpu"), { 2 }, { 2, 2 })
    check.gradient(function(x) return norm(x) end,
        { sm.tensor({ -1, 2, 0.5, 0.8 }, { 2, 2 }, { device = device }) })
    check.fails("width on the last axis", function() norm(sm.tensor({ 1 }, nil, { device = device })) end)

    local contiguous = sm.tensor({ 1, 3, 4, 0, 2, 4, -3, 1 }, { 2, 2, 2 }, { device = device })
    local strided = sm.tensor({ 1, 3, 2, 4, 4, 0, -3, 1 }, { 2, 2, 2 }, { device = device }):transpose(1, 2)
    local dense_output, strided_output = norm(contiguous):to("cpu"), norm(strided):to("cpu")
    assert((dense_output - strided_output):abs():max():get() <= 1e-6)
    check.gradient(function(x) return norm(x) end, { contiguous })
    local empty = sm.tensor({}, { 0, 2, 2 }, { device = device })
    check.tensor(norm(empty), { 0, 2, 2 }, {})

    do
        local transform_norm = sm.nn.LayerNorm(4, 1e-3, device)
        local point = sm.tensor({ 0.2, -0.4, 0.7, 0.1, -0.3, 0.5, 0.2, -0.1 }, { 2, 4 }, { device = device })
        local direction = sm.tensor({ 0.1, 0.2, -0.1, 0.3, 0.2, -0.1, 0.3, 0.1 }, { 2, 4 }, { device = device })
        local function objective(value)
            local output = transform_norm(value)
            return (output * output * output):sum()
        end
        local first = sm.grad(objective)
        local reverse = sm.grad(function(value)
            return (first(value) * direction):sum()
        end)(point)
        local _, mixed = sm.jvp(first, { point }, { direction })
        assert((reverse - mixed):abs():max():get() <= 1e-4,
            "LayerNorm jvp(grad) differs from grad(grad)")
    end

    local compiled = sm.jit(norm)
    local compiled_input = sm.tensor({ -1, 2, 0.5, 0.8 }, { 2, 2 }, { device = device })
    local eager_output = sm.no_grad(function() return norm(compiled_input) end)
    local compiled_output = sm.no_grad(function() return compiled(compiled_input) end)
    assert((compiled_output - eager_output):abs():max():get() <= 1e-6, "LayerNorm JIT output differs from eager")

    if device == "cuda" then
        for _, width in ipairs({ 1, 33, 128, 129, 383, 384, 512, 513 }) do compare_with_cpu(width) end
        compare_with_cpu(384, 2^18)
        local wide = sm.nn.LayerNorm(384, nil, device)
        local values = {}
        for i = 1, 384 do values[i] = i / 128 end
        local wide_input = sm.tensor(values, { 1, 1, 384 }, { device = device })
        local _, allocations = check.allocations(wide, wide_input)
        assert(allocations == 3, "tracked/normal LayerNorm should use normalization, gain, and bias tensors")
        sm.no_grad(function()
            local affine_input = sm.tensor({ 0.2, -0.4, 1.1, 0.3, -0.8, 0.6 }, { 2, 3 }, { device = device })
            local layer = sm.nn.LayerNorm(3, 1e-3, device)
            local reference = require("snowmoon.ops.composites.layer_norm")(affine_input, 2, 3, 1e-3) * layer.weight + layer.bias
            local fused, fused_allocations = check.allocations(function() return layer(affine_input) end)
            assert(fused_allocations == 1, "fused CUDA LayerNorm affine inference should allocate one output")
            assert((fused - reference):abs():max():get() <= 1e-6, "fused CUDA LayerNorm affine differs from composition")
        end)
        check_recomputed_rows()
        print("PASS CUDA LayerNorm output and gradients, offset rows, and wide-row fallback")
        print("PASS CUDA LayerNorm row statistics, saved input versions, and retained snapshots")
    end
end
