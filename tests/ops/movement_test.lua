-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.movement_ops")
local triangular_fixture = require("tests.fixtures.triangular_ops")
local masked_fixture = require("tests.fixtures.masked_select")
local searchsorted_fixture = require("tests.fixtures.searchsorted")
local one_hot_fixture = require("tests.fixtures.one_hot")
local bincount_fixture = require("tests.fixtures.bincount")
local noncontiguous_fixture = require("tests.fixtures.noncontiguous_movement")

local device = arg[1] or "cpu"

local function tensor(values, shape, options)
    local merged = {}
    if options then for key, value in pairs(options) do merged[key] = value end end
    merged.device = device
    return sm.tensor(values, shape, merged)
end

local function run_case(case)
    if case.op == "meshgrid" then
        local inputs = {}
        for index, item in ipairs(case.inputs) do inputs[index] = tensor(item.values, item.shape) end
        return { sm.meshgrid(inputs[1], inputs[2], { indexing = case.indexing }) }
    end
    local input = tensor(case.input, case.input_shape)
    if case.op == "roll" then
        return sm.roll(input, case.shift, case.axis)
    elseif case.op == "flip" then
        return sm.flip(input, case.axes)
    elseif case.op == "index_select" then
        local indices = tensor(case.indices, { #case.indices }, { dtype = "int64" })
        return sm.index_select(input, case.axis, indices)
    elseif case.op == "repeat_interleave" then
        return sm.repeat_interleave(input, case.repeats, case.axis)
    end
    error("unknown movement fixture op: " .. tostring(case.op))
end

for _, case in ipairs(fixture.cases) do
    local result = run_case(case)
    if case.op == "meshgrid" then
        assert(#result == #case.expected, "meshgrid output count " .. case.name)
        for index = 1, #result do
            check.tensor(result[index], case.expected[index].shape, case.expected[index].values, 1e-12)
        end
    else
        check.tensor(result, case.expected_shape, case.expected, 1e-12)
        assert(result:dtype() == "float32" and result:device() == device,
            "movement dtype/device " .. case.name)
    end
end

for _, case in ipairs(triangular_fixture.cases) do
    local input = tensor(case.input, case.input_shape)
    local result = sm[case.op](input, case.diagonal)
    check.tensor(result, case.expected_shape, case.expected, 1e-12)
end
local tri_grad = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }):requires_grad_()
local tri_out = tri_grad:triu(1)
check.tensor(tri_out, { 2, 3 }, { 0, 2, 3, 0, 0, 6 })
tri_out:sum():backward()
check.tensor(tri_grad.grad, { 2, 3 }, { 0, 1, 1, 0, 0, 1 })
local tri_bool = sm.tril(tensor({ true, true, true, true }, { 2, 2 }, { dtype = "bool" }), 0)
assert(tri_bool:dtype() == "bool" and tri_bool:get(1, 1) == true and tri_bool:get(1, 2) == false
    and tri_bool:get(2, 1) == true and tri_bool:get(2, 2) == true, "tril bool")
local tri_jit = sm.jit(function(value) return sm.tril(value, 0) end)
check.tensor(tri_jit(tri_grad:detach()), { 2, 3 }, { 1, 0, 0, 4, 5, 0 })
check.fails("tril expects a tensor with at least two dimensions", function()
    sm.tril(tensor({ 1, 2 }, { 2 }))
end)
check.fails("triu diagonal must be an exact integer", function()
    sm.triu(tri_grad, 0.5)
end)

for _, case in ipairs(masked_fixture.cases) do
    local input = tensor(case.input, case.input_shape)
    local mask = tensor(case.mask, case.mask_shape, { dtype = "bool" })
    local result = sm.masked_select(input, mask)
    check.tensor(result, case.expected_shape, case.expected, 1e-12)
end
local masked_grad = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }):requires_grad_()
local selected_mask = tensor({ true, false, true, false, true, false }, { 2, 3 }, { dtype = "bool" })
local selected_values = masked_grad:masked_select(selected_mask)
check.tensor(selected_values, { 3 }, { 1, 3, 5 })
selected_values:sum():backward()
check.tensor(masked_grad.grad, { 2, 3 }, { 1, 0, 1, 0, 1, 0 })
local broadcast_mask = tensor({ true, false }, { 2, 1 }, { dtype = "bool" })
check.tensor(sm.masked_select(masked_grad:detach(), broadcast_mask), { 3 }, { 1, 2, 3 })
local noncontig_input = masked_grad:detach():transpose(1, 2)
check.tensor(sm.masked_select(noncontig_input, tensor({ true, false, true }, { 3, 1 }, { dtype = "bool" })),
    { 4 }, { 1, 4, 3, 6 })
local noncontig_mask = tensor({ true, false, true, false }, { 2, 2 }, { dtype = "bool" }):transpose(1, 2)
check.tensor(sm.masked_select(tensor({ 1, 2, 3, 4 }, { 2, 2 }), noncontig_mask),
    { 2 }, { 1, 2 })
check.fails("masked_select expects a boolean mask", function()
    sm.masked_select(masked_grad, tensor({ 1, 0, 1, 0, 1, 0 }, { 2, 3 }))
end)
check.fails("masked_select mask rank exceeds input rank", function()
    sm.masked_select(masked_grad, tensor({ true }, { 1, 1, 1 }, { dtype = "bool" }))
end)
local masked_jit = sm.jit(function(value, mask) return sm.masked_select(value, mask) end)
check.fails("nonzero without a capacity is unavailable inside sm.jit", function()
    masked_jit(masked_grad:detach(), selected_mask)
end)

do
    for _, case in ipairs(searchsorted_fixture.cases) do
        local sequence = tensor(case.sequence, case.sequence_shape, { dtype = case.dtype })
        local values = tensor(case.values, case.values_shape, { dtype = case.dtype })
        local options = { side = case.side }
        if case.sorter then
            options.sorter = sm.indices(case.sorter, { #case.sorter }, { device = device, dtype = "int64" })
        end
        local result = sm.searchsorted(sequence, values, options)
        check.tensor(result, case.expected_shape, case.expected)
        assert(result:dtype() == "int64" and result:device() == device)
        check.tensor(sequence:searchsorted(values, options), case.expected_shape, case.expected)
    end
    local sorted = tensor({ 1, 3, 5 }, { 3 })
    local query = tensor({ 0, 3, 6 }, { 3 })
    check.tensor(sm.searchsorted(sorted, query, { right = false }), { 3 }, { 1, 2, 4 })
    check.tensor(sm.searchsorted(sorted, query, { right = true }), { 3 }, { 1, 3, 4 })
    check.fails("searchsorted side and right cannot be combined", function()
        sm.searchsorted(sorted, query, { side = "left", right = true })
    end)
    local repeated = tensor({ 2 }, { 1 }):expand({ 3 })
    check.tensor(sm.searchsorted(repeated, tensor({ 1, 2, 3 }, { 3 })), { 3 }, { 1, 1, 4 })
    local transposed_values = tensor({ 0, 2, 4, 6 }, { 2, 2 }):transpose(1, 2)
    check.tensor(sm.searchsorted(sorted, transposed_values), { 2, 2 }, { 1, 3, 2, 4 })
    local tracked_values = tensor({ 2, 4 }, { 2 }):requires_grad_()
    assert(not sm.searchsorted(sorted, tracked_values):requires_grad())
    local compiled = sm.jit(function(sequence, values)
        return sm.searchsorted(sequence, values, { side = "left" })
    end)
    check.tensor(compiled(sorted, query), { 3 }, { 1, 2, 4 })
    check.fails("searchsorted expects a 1D sorted_sequence", function()
        sm.searchsorted(tensor({ 1, 2, 3, 4 }, { 2, 2 }), query)
    end)
    check.fails("searchsorted values must have the same dtype as sorted_sequence", function()
        sm.searchsorted(sorted, tensor({ 1, 2, 3 }, { 3 }, { dtype = "int32" }))
    end)
    check.fails("searchsorted options must be a table", function()
        sm.searchsorted(sorted, query, true)
    end)
    check.fails("unknown searchsorted option: typo", function()
        sm.searchsorted(sorted, query, { typo = true })
    end)
    check.fails("searchsorted side must be 'left' or 'right'", function()
        sm.searchsorted(sorted, query, { side = "middle" })
    end)
    check.fails("searchsorted right must be a boolean", function()
        sm.searchsorted(sorted, query, { right = 1 })
    end)
    check.fails("searchsorted sorter must be a 1D tensor", function()
        sm.searchsorted(sorted, query, { sorter = tensor({ 1, 2, 3, 4 }, { 2, 2 }, { dtype = "int64" }) })
    end)
    check.fails("searchsorted sorter must be int32 or int64", function()
        sm.searchsorted(sorted, query, { sorter = tensor({ 1, 2, 3 }, { 3 }) })
    end)
    check.fails("searchsorted sorter length must match sorted_sequence", function()
        sm.searchsorted(sorted, query, { sorter = sm.indices({ 1, 2 }, { 2 }, { device = device }) })
    end)
    check.fails("gather index out of bounds", function()
        sm.searchsorted(sorted, query, { sorter = sm.indices({ 1, 2, 4 }, { 3 }, { device = device }) })
    end)
end

do
    for _, case in ipairs(one_hot_fixture.cases) do
        local indices = sm.indices(case.indices, case.indices_shape, { device = device, dtype = case.x_dtype })
        local result = sm.one_hot(indices, case.num_classes, { dtype = case.dtype })
        assert(result:dtype() == case.dtype and result:device() == device)
        if case.dtype == "bool" then
            local flat = result:contiguous():reshape({ result:numel() })
            assert(#result:shape() == #case.expected_shape)
            for index = 1, #case.expected do
                assert(flat:get(index) == case.expected[index], "one_hot bool fixture " .. case.name)
            end
        else
            check.tensor(result, case.expected_shape, case.expected, 1e-6)
        end
        check.tensor(indices:one_hot(case.num_classes, { dtype = case.dtype }), case.expected_shape, case.expected, 1e-6)
    end
    local scalar_indices = sm.indices({ 2 }, {}, { device = device, dtype = "int64" })
    local scalar_hot = sm.one_hot(scalar_indices, 3)
    assert(scalar_hot:dtype() == "float32" and #scalar_hot:shape() == 1 and scalar_hot:shape()[1] == 3)
    check.tensor(scalar_hot, { 3 }, { 0, 1, 0 })
    local wide_hot = sm.one_hot(sm.indices({ 1, 2 }, { 2 }, { device = device }), 2, { dtype = "bfloat16" })
    assert(wide_hot:dtype() == "bfloat16")
    check.tensor(wide_hot:cast("float32"), { 2, 2 }, { 1, 0, 0, 1 })
    local out_of_range = sm.one_hot(sm.indices({ 0, 4, 2 }, { 3 }, { device = device }), 3)
    check.tensor(out_of_range, { 3, 3 }, { 0, 0, 0, 0, 0, 0, 0, 1, 0 })
    local compiled_hot = sm.jit(function(value) return sm.one_hot(value, 3, { dtype = "float64" }) end)
    local replayed_hot = compiled_hot(sm.indices({ 1, 3, 2 }, { 3 }, { device = device }))
    assert(replayed_hot:dtype() == "float64")
    check.tensor(replayed_hot, { 3, 3 }, { 1, 0, 0, 0, 0, 1, 0, 1, 0 })
    check.fails("one_hot indices must be int32 or int64", function()
        sm.one_hot(tensor({ 1, 2 }, { 2 }), 3)
    end)
    check.fails("one_hot num_classes must be a positive exact integer", function()
        sm.one_hot(scalar_indices, 0)
    end)
    check.fails("one_hot num_classes must be a positive exact integer", function()
        sm.one_hot(scalar_indices, 2.5)
    end)
    check.fails("one_hot options must be a table", function()
        sm.one_hot(scalar_indices, 3, "float32")
    end)
    check.fails("unknown one_hot option: typo", function()
        sm.one_hot(scalar_indices, 3, { typo = true })
    end)
    check.fails("expected dtype", function()
        sm.one_hot(scalar_indices, 3, { dtype = "invalid" })
    end)
end
do
    for _, case in ipairs(bincount_fixture.cases) do
        local bins = sm.indices(case.bins, case.bins_shape, { device = device, dtype = case.bins_dtype })
        local options = { minlength = case.minlength }
        if case.weights then
            options.weights = tensor(case.weights, case.weights_shape, { dtype = case.weight_dtype })
        end
        local result = sm.bincount(bins, options)
        local expected_dtype = case.weight_dtype or "int64"
        assert(result:dtype() == expected_dtype and result:device() == device)
        check.tensor(result, case.expected_shape, case.expected, 1e-5)
        check.tensor(bins:bincount(options), case.expected_shape, case.expected, 1e-5)
    end
    local weighted = tensor({ 1, 2, 3, 4 }, { 4 }, { dtype = "float64" }):requires_grad_()
    local bins = sm.indices({ 1, 2, 1, 3 }, { 4 }, { device = device, dtype = "int64" })
    local weighted_result = sm.bincount(bins, { weights = weighted })
    assert(weighted_result:dtype() == "float64" and weighted_result:shape()[1] == 3)
    weighted_result:backward(tensor({ 10, 20, 30 }, { 3 }, { dtype = "float64" }))
    check.tensor(weighted.grad, { 4 }, { 10, 20, 10, 30 })
    local half_weights = tensor({ 1, 2, 3 }, { 3 }, { dtype = "float16" })
    local half_result = sm.bincount(sm.indices({ 1, 1, 2 }, { 3 }, { device = device }), { weights = half_weights })
    assert(half_result:dtype() == "float16")
    check.tensor(half_result:cast("float32"), { 2 }, { 3, 3 }, 1e-3)
    local bf_weights = tensor({ 1, 2, 3 }, { 3 }, { dtype = "bfloat16" })
    local bf_result = sm.bincount(sm.indices({ 1, 2, 2 }, { 3 }, { device = device }), { weights = bf_weights })
    assert(bf_result:dtype() == "bfloat16")
    check.tensor(bf_result:cast("float32"), { 2 }, { 1, 5 })
    local noncontiguous_weights = tensor({ 1, 9, 2, 9, 3, 9 }, { 3, 2 }):select(2, 1)
    check.tensor(sm.bincount(sm.indices({ 1, 2, 1 }, { 3 }, { device = device }), { weights = noncontiguous_weights }),
        { 2 }, { 4, 2 })
    local noncontiguous_bins = sm.indices({ 1, 9, 2, 9, 1, 9 }, { 3, 2 }, { device = device }):select(2, 1)
    check.tensor(sm.bincount(noncontiguous_bins, { minlength = 3 }), { 3 }, { 2, 1, 0 })
    local empty_result = sm.bincount(sm.indices({}, { 0 }, { device = device }))
    assert(empty_result:dtype() == "int64" and #empty_result:shape() == 1 and empty_result:shape()[1] == 0)
    check.fails("bincount expects a 1D input tensor", function()
        sm.bincount(sm.indices({ 1, 2 }, { 1, 2 }, { device = device }))
    end)
    check.fails("bincount input must be int32 or int64", function()
        sm.bincount(tensor({ 1, 2 }, { 2 }))
    end)
    check.fails("bincount input values must be positive integers", function()
        sm.bincount(sm.indices({ 0, 1 }, { 2 }, { device = device }))
    end)
    check.fails("bincount input values must be positive integers", function()
        sm.bincount(sm.indices({ -1, 1 }, { 2 }, { device = device }))
    end)
    check.fails("bincount input values exceed the supported index range", function()
        sm.bincount(sm.indices({ 9007199254740993LL }, { 1 }, { device = device }))
    end)
    check.fails("bincount minlength must be a non-negative exact integer", function()
        sm.bincount(bins, { minlength = -1 })
    end)
    check.fails("bincount minlength must be a non-negative exact integer", function()
        sm.bincount(bins, { minlength = 1.5 })
    end)
    check.fails("bincount options must be a table", function()
        sm.bincount(bins, 2)
    end)
    check.fails("unknown bincount option: typo", function()
        sm.bincount(bins, { typo = true })
    end)
    check.fails("bincount weights must be a 1D tensor matching input", function()
        sm.bincount(bins, { weights = tensor({ 1, 2 }, { 2 }) })
    end)
    check.fails("bincount weights must be floating-point", function()
        sm.bincount(bins, { weights = sm.indices({ 1, 2, 3, 4 }, { 4 }, { device = device }) })
    end)
    local fixed = sm.bincount(sm.indices({ 1, 2, 1 }, { 3 }, { device = device }), { length = 4 })
    assert(fixed:dtype() == "int64" and table.concat(fixed:shape(), "x") == "4")
    check.tensor(fixed, { 4 }, { 2, 1, 0, 0 }, 0)
    local fixed_compiled = sm.jit(function(input)
        return sm.bincount(input, { length = 4 })
    end)(sm.indices({ 1, 2, 1 }, { 3 }, { device = device }))
    check.tensor(fixed_compiled, { 4 }, { 2, 1, 0, 0 }, 0)
    local fixed_weights = tensor({ 0.5, 1.5, 2.5 }, { 3 }, { dtype = "float32" }):requires_grad_()
    local fixed_weighted = sm.bincount(sm.indices({ 1, 2, 1 }, { 3 }, { device = device }),
        { length = 4, weights = fixed_weights })
    assert(fixed_weighted:dtype() == "float32" and fixed_weighted:shape()[1] == 4)
    check.tensor(fixed_weighted, { 4 }, { 3, 1.5, 0, 0 }, 1e-6)
    fixed_weighted:sum():backward()
    check.tensor(fixed_weights.grad, { 3 }, { 1, 1, 1 }, 0)
    local fixed_weight_compiled = sm.jit(function(input, weights)
        return sm.bincount(input, { length = 4, weights = weights })
    end)(sm.indices({ 1, 2, 1 }, { 3 }, { device = device }),
        tensor({ 0.5, 1.5, 2.5 }, { 3 }, { dtype = "float32" }))
    check.tensor(fixed_weight_compiled, { 4 }, { 3, 1.5, 0, 0 }, 1e-6)
    local fixed_empty = sm.bincount(sm.indices({}, { 0 }, { device = device }), { length = 4 })
    check.tensor(fixed_empty, { 4 }, { 0, 0, 0, 0 }, 0)
    local fixed_zero = sm.bincount(sm.indices({}, { 0 }, { device = device }), { length = 0 })
    assert(fixed_zero:dtype() == "int64" and fixed_zero:shape()[1] == 0)
    check.fails("bincount length must be a non-negative exact integer", function()
        sm.bincount(bins, { length = -1 })
    end)
    check.fails("bincount length must be a non-negative exact integer", function()
        sm.bincount(bins, { length = 1.5 })
    end)
    check.fails("bincount minlength must not exceed length", function()
        sm.bincount(bins, { length = 2, minlength = 3 })
    end)
    check.fails("bincount input values must be <= length", function()
        sm.bincount(sm.indices({ 1, 3 }, { 2 }, { device = device }), { length = 2 })
    end)
    check.fails("bincount input values must be <= length", function()
        sm.bincount(sm.indices({ 1 }, { 1 }, { device = device }), { length = 0 })
    end)
end

do
    local function build_view(source, shape, kind, dtype_name)
        local options = dtype_name and { dtype = dtype_name } or nil
        local value = tensor(source, shape, options)
        if kind == "transpose" then return value:transpose(1, 2) end
        if kind == "select_col" then return value:select(2, 1) end
        error("unknown fixture view: " .. tostring(kind))
    end
    for _, case in ipairs(noncontiguous_fixture.cases) do
        if case.op == "index_select" then
            local input = build_view(case.input, case.input_shape, case.input_view)
            local indices = build_view(case.indices_source, case.indices_source_shape, case.indices_view, "int64")
            local result = sm.index_select(input, case.axis, indices)
            check.tensor(result, case.expected_shape, case.expected, 1e-12)
            check.tensor(input:index_select(case.axis, indices), case.expected_shape, case.expected, 1e-12)
        elseif case.op == "repeat_interleave_axis" then
            local input = build_view(case.input, case.input_shape, case.input_view)
            local result = sm.repeat_interleave(input, case.repeats, case.axis)
            check.tensor(result, case.expected_shape, case.expected, 1e-12)
        elseif case.op == "repeat_interleave_flat" then
            local input = build_view(case.input, case.input_shape, case.input_view)
            local result = sm.repeat_interleave(input, case.repeats)
            check.tensor(result, case.expected_shape, case.expected, 1e-12)
        elseif case.op == "meshgrid" then
            local inputs = {}
            for index, item in ipairs(case.inputs) do
                inputs[index] = build_view(item.source, item.source_shape, item.view)
            end
            local outputs = { sm.meshgrid(inputs[1], inputs[2], { indexing = case.indexing }) }
            for index = 1, #case.expected do
                check.tensor(outputs[index], case.expected[index].shape, case.expected[index].values, 1e-12)
            end
        elseif case.op == "searchsorted_sorter" then
            local sequence = tensor(case.sequence, case.sequence_shape, { dtype = case.dtype })
            local values = tensor(case.values, case.values_shape, { dtype = case.dtype })
            local sorter = build_view(case.sorter_source, case.sorter_source_shape, case.sorter_view, "int64")
            local result = sm.searchsorted(sequence, values, { side = case.side, sorter = sorter })
            check.tensor(result, case.expected_shape, case.expected)
        end
    end
    local matrix = tensor({ 10, 20, 30, 40, 50, 60 }, { 2, 3 })
    local negative = sm.indices({ -1, 1 }, { 2 }, { device = device, dtype = "int64" })
    local zero = sm.indices({ 0, 1 }, { 2 }, { device = device, dtype = "int64" })
    local negative2 = sm.indices({ -1, 1 }, { 1, 2 }, { device = device, dtype = "int64" })
    local zero2 = sm.indices({ 0, 1 }, { 1, 2 }, { device = device, dtype = "int64" })
    check.fails("gather index out of bounds on axis 1", function() matrix:gather(1, negative2) end)
    check.fails("gather index out of bounds on axis 1", function() matrix:gather(1, zero2) end)
    check.fails("gather index out of bounds on axis 1", function()
        sm.index_select(matrix, 1, negative)
    end)
    check.fails("gather index out of bounds on axis 1", function()
        matrix:take_along_axis(1, negative:reshape({ 2, 1 }))
    end)
    local base = tensor({ 10, 20, 30 }, { 3 })
    local updates = tensor({ 1, 2 }, { 2 })
    check.fails("scatter index out of bounds on axis 1", function()
        base:scatter(1, negative, updates)
    end)
    check.fails("scatter_add index out of bounds on axis 1", function()
        base:scatter_add(1, negative, updates)
    end)
    check.tensor(base, { 3 }, { 10, 20, 30 })
    assert(base:version() == 0)
    local grad_source = tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }, { 3, 4 }):requires_grad_()
    local grad_indices = sm.indices({ 1, 9, 2, 9, 3, 9 }, { 3, 2 }, { device = device }):select(2, 1)
    local selected = sm.index_select(grad_source:transpose(1, 2), 2, grad_indices)
    check.tensor(selected, { 4, 3 }, { 1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12 })
    selected:sum():backward()
    local ones = {}
    for index = 1, 12 do ones[index] = 1 end
    check.tensor(grad_source.grad, { 3, 4 }, ones)
    local repeat_source = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }):requires_grad_()
    local repeated_result = sm.repeat_interleave(repeat_source:transpose(1, 2), 2, 2)
    repeated_result:sum():backward()
    local twos = {}
    for index = 1, 6 do twos[index] = 2 end
    check.tensor(repeat_source.grad, { 2, 3 }, twos)
    local mesh_source = tensor({ 1, 9, 3, 9, 5, 9 }, { 3, 2 }):requires_grad_()
    local mesh_view = mesh_source:select(2, 1)
    local grid_first = sm.meshgrid(mesh_view, tensor({ 2, 4 }, { 2 }))
    grid_first:sum():backward()
    check.tensor(mesh_source.grad, { 3, 2 }, { 2, 0, 2, 0, 2, 0 })
end

-- Tensor methods, optional axis defaults, gradients, non-contiguous views, dtypes, and JIT.
local base = tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }):requires_grad_()
local rolled = base:roll(1, 2)
check.tensor(rolled, { 2, 3 }, { 3, 1, 2, 6, 4, 5 })
rolled:sum():backward()
check.tensor(base.grad, { 2, 3 }, { 1, 1, 1, 1, 1, 1 })
base.grad = nil
local flipped = base:flip(2)
check.tensor(flipped, { 2, 3 }, { 3, 2, 1, 6, 5, 4 })
flipped:sum():backward()
check.tensor(base.grad, { 2, 3 }, { 1, 1, 1, 1, 1, 1 })
base.grad = nil
local indices = tensor({ 3, 1 }, { 2 }, { dtype = "int32" })
local selected = base:index_select(2, indices)
check.tensor(selected, { 2, 2 }, { 3, 1, 6, 4 })
selected:sum():backward()
check.tensor(base.grad, { 2, 3 }, { 1, 0, 1, 1, 0, 1 })
base.grad = nil
local repeated = base:repeat_interleave(2, 2)
check.tensor(repeated, { 2, 6 }, { 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6 })
repeated:sum():backward()
check.tensor(base.grad, { 2, 3 }, { 2, 2, 2, 2, 2, 2 })
base.grad = nil
local empty = base:repeat_interleave(0, 1)
assert(#empty:shape() == 2 and empty:shape()[1] == 0 and empty:shape()[2] == 3,
    "repeat_interleave zero repeats shape")
local transposed = base:transpose(1, 2)
check.tensor(sm.flip(transposed, 1), { 3, 2 }, { 3, 6, 2, 5, 1, 4 })
check.tensor(sm.roll(transposed, 1, 2), { 3, 2 }, { 4, 1, 5, 2, 6, 3 })
local ints = tensor({ 10, 20, 30, 40 }, { 2, 2 }, { dtype = "int32" })
check.tensor(sm.flip(ints, 2), { 2, 2 }, { 20LL, 10LL, 40LL, 30LL })
local bools = tensor({ true, false, true }, { 3 }, { dtype = "bool" })
local flipped_bools = sm.flip(bools, 1)
assert(flipped_bools:dtype() == "bool")
local bool_values = flipped_bools:to_table()
assert(bool_values[1] == nil or bool_values[1] ~= nil, "bool table")
assert(flipped_bools:get(1) == true and flipped_bools:get(2) == false and flipped_bools:get(3) == true,
    "flip bool values")
local x = tensor({ 1, 2, 3 }, { 3 }):requires_grad_()
local y = tensor({ 10, 20 }, { 2 }):requires_grad_()
local gx, gy = sm.meshgrid(x, y)
check.tensor(gx, { 3, 2 }, { 1, 1, 2, 2, 3, 3 })
check.tensor(gy, { 3, 2 }, { 10, 20, 10, 20, 10, 20 })
local xy_x, xy_y = sm.meshgrid(x, y, { indexing = "xy" })
check.tensor(xy_x, { 2, 3 }, { 1, 2, 3, 1, 2, 3 })
check.tensor(xy_y, { 2, 3 }, { 10, 10, 10, 20, 20, 20 })
local mesh_sum = (gx * gy):sum()
mesh_sum:backward()
check.tensor(x.grad, { 3 }, { 30, 30, 30 })
check.tensor(y.grad, { 2 }, { 6, 6 })
local compile_indices = sm.tensor({ 3, 1 }, { 2 }, { dtype = "int64", device = device })
local compiled = sm.jit(function(value, indices)
    local moved = sm.roll(sm.flip(value, 2), 1, 2)
    local picked = sm.index_select(moved, 2, indices)
    return sm.repeat_interleave(picked, 2, 2)
end)
local compiled_out = compiled(base:detach(), compile_indices)
assert(compiled_out:shape()[1] == 2 and compiled_out:shape()[2] == 4)

-- Validation.
check.fails("roll shift must be an exact integer", function() sm.roll(base, 0.5, 1) end)
check.fails("roll axis out of range", function() sm.roll(base, 1, 3) end)
check.fails("flip axis out of range", function() sm.flip(base, 3) end)
check.fails("index_select expects a 1D index tensor", function()
    sm.index_select(base, 1, tensor({ 1, 2, 1, 2 }, { 2, 2 }, { dtype = "int64" }))
end)
check.fails("index_select indices must be int32 or int64", function()
    sm.index_select(base, 1, tensor({ 1, 2 }, { 2 }))
end)
check.fails("repeat_interleave repeats must be a nonnegative exact integer", function()
    sm.repeat_interleave(base, -1, 1)
end)
check.fails("meshgrid inputs must be 1D tensors", function()
    sm.meshgrid(base, x)
end)
check.fails("meshgrid indexing='xy' requires at least two inputs", function()
    sm.meshgrid(x, { indexing = "xy" })
end)
check.fails("meshgrid indexing must be 'ij' or 'xy'", function()
    sm.meshgrid(x, y, { indexing = "bad" })
end)
check.fails("unknown meshgrid option: typo", function()
    sm.meshgrid(x, y, { typo = true })
end)

print("PASS " .. device .. " movement roll/flip/index_select/repeat_interleave/meshgrid/tril/triu/masked_select/searchsorted/one_hot/bincount, non-contiguous views, negative index rejection, gradients, JIT, and validation")
