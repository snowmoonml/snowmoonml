-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local blas = require("snowmoon.backend.blas_layout")
local cpu = require("snowmoon.backend.cpu.elementwise")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local metal = require("snowmoon.backend.metal.device")
local storage = require("snowmoon.core.storage")
local tensor = require("snowmoon.core.tensor")

ffi.cdef[[
typedef struct { uint32_t rank, shape[16], strides[16]; } sm_metal_layout;
typedef struct { uint32_t input_offset, output_offset, item_bytes; sm_metal_layout input, output; } sm_metal_copy;
typedef struct {
    uint32_t operation, scalar_mask, boolean_mask, bindings[3], offsets[3];
    float scalars[3];
    sm_metal_layout inputs[3];
} sm_metal_pointwise;
typedef struct {
    uint32_t operation, input_offset, width, index_words;
    sm_metal_layout groups, reduction;
} sm_metal_reduction;
typedef struct {
    uint32_t rows, columns, inner, a_offset, b_offset, a_rows, a_inner, b_inner, b_columns;
    sm_metal_layout a_batches, b_batches;
} sm_metal_matmul_parameters;
typedef struct {
    uint32_t width, source_offset, label_offset, label_stride, words, row_stride, column_stride;
} sm_metal_class;
]]

local ops = {}
local operations = {
    add = 0, sub = 1, mul = 2, div = 3, neg = 4, exp = 5, log = 6, sqrt = 7, tanh = 8, abs = 9,
    eq = 10, lt = 11, le = 12, where = 13, maximum = 14, minimum = 15, sigmoid = 16,
    sigmoid_backward = 17, softplus = 18, log1p = 19, expm1 = 20, pow = 21, logaddexp = 22,
    weighted_log_probability = 23, erf = 24,
}

local function describe(target, shape, strides)
    assert(#shape <= 16, "Metal kernels support tensors of rank at most 16")
    target.rank = #shape
    for axis, extent in ipairs(shape) do
        local stride = strides[axis]
        assert(extent < 2^32 and stride < 2^32, "Metal tensor layout exceeds the index range")
        target.shape[axis - 1], target.strides[axis - 1] = extent, stride
    end
end

local function fp32(state)
    assert(state.buffer.dtype == "float32", "Metal arithmetic requires float32 tensors")
end

function ops.copy(output, input)
    if output.count == 0 then return end
    local parameters = ffi.new("sm_metal_copy")
    parameters.input_offset, parameters.output_offset = input.offset, output.offset
    parameters.item_bytes = dtype.resolve(output.buffer.dtype).bytes
    describe(parameters.input, input.shape, input.strides)
    describe(parameters.output, output.shape, output.strides)
    metal.dispatch("copy_strided", { input.buffer, output.buffer }, parameters, output.count)
end

function ops.transfer(output, _, inputs)
    local input = inputs[1]
    if output.count == 0 then return end
    local source, target = input.buffer.device, output.buffer.device
    if source == "metal" and target == "metal" then return ops.copy(output, input) end
    assert(source == "cpu" or target == "cpu", "transfer between CUDA and Metal through CPU")
    local bytes = dtype.resolve(input.buffer.dtype).bytes
    if source == "cpu" then
        -- Only the newly allocated Metal destination is mapped in this path.
        cpu.pack(output.buffer.data, input)
        if input.buffer.index_version == storage.version(input.buffer) then
            storage.record_index_bounds(output.buffer, input.buffer.has_padding and 0 or 1, input.buffer.index_limit)
        end
        return
    end
    if not layout.is_contiguous(input) then
        local packed = tensor.state(tensor.empty(input.shape, "metal", input.buffer.dtype))
        ops.copy(packed, input)
        input = packed
    end
    memory.copy(output.buffer.data, "cpu", input.buffer.data + input.offset, source, input.count * bytes, input)
end

local function bind_unique(buffers, source)
    for index, buffer in ipairs(buffers) do
        if buffer.native == source.native then return index - 1 end
    end
    local binding = #buffers
    buffers[binding + 1] = source
    return binding
end

function ops.pointwise(name)
    local operation = operations[name]
    if operation == nil then return end
    return function(output, plan, inputs)
        fp32(output)
        if output.count == 0 then return end
        local parameters = ffi.new("sm_metal_pointwise")
        parameters.operation = operation
        local buffers = {}
        for index = 1, 3 do
            local source = inputs[index]
            if not source or not source.buffer then
                parameters.scalar_mask = parameters.scalar_mask + 2^(index - 1)
                parameters.scalars[index - 1] = source and source.scalar or 0
            else
                if name == "where" and index == 1 and source.buffer.dtype == "bool" then
                    parameters.boolean_mask = 1
                else
                    fp32(source)
                end
                parameters.offsets[index - 1] = source.offset
                describe(parameters.inputs[index - 1], plan.shape, plan.input_strides[index])
                parameters.bindings[index - 1] = bind_unique(buffers, source.buffer)
            end
        end
        local inputs_count = #buffers
        buffers[inputs_count + 1] = output.buffer
        metal.dispatch("pointwise_" .. inputs_count, buffers, parameters, output.count)
    end
end

function ops.reduction(method)
    return function(output, plan, inputs)
        local source = inputs[1]
        fp32(source)
        if output.count == 0 then return end
        if plan.reduction_count == 0 then
            fp32(output)
            local value = ffi.new("float[1]", method == 1 and 0 / 0 or 0)
            metal.dispatch("fill_fp32", { output.buffer }, value, output.count)
            return
        end
        local parameters = ffi.new("sm_metal_reduction")
        local words = 0
        if plan.indices then
            words = dtype.resolve(output.buffer.dtype).bytes / 4
        else
            fp32(output)
        end
        parameters.operation = method
        parameters.input_offset = source.offset
        parameters.width, parameters.index_words = plan.reduction_count, words
        describe(parameters.groups, plan.shape, plan.output_strides)
        describe(parameters.reduction, plan.reduction_shape, plan.reduction_strides)
        metal.dispatch("reduce_values", { source.buffer, output.buffer }, parameters, output.count, true)
    end
end

function ops.matmul(output, plan, inputs)
    local a, b = inputs[1], inputs[2]
    fp32(a)
    fp32(b)
    if output.count == 0 then return end
    if plan.inner == 0 then
        metal.zero(output.buffer.data, output.count * 4, output.buffer)
        return
    end
    local a_transpose, a_stride = blas(plan.rows, plan.inner, plan.left_row_stride, plan.left_inner_stride)
    local b_transpose, b_stride = blas(plan.inner, plan.columns, plan.right_inner_stride, plan.right_column_stride)
    local shared = a.buffer.native == b.buffer.native
    -- Treat fully packed matrices and their transposes as MPS matrices. The
    -- strided kernel also handles broadcasts, gaps, and arbitrary batch layouts.
    if not shared and plan.batches == 1 and a_stride == (a_transpose and plan.rows or plan.inner)
        and b_stride == (b_transpose and plan.inner or plan.columns) then
        return metal.matmul(output, plan, a, b, a_transpose, b_transpose, a_stride, b_stride)
    end

    local parameters = ffi.new("sm_metal_matmul_parameters")
    parameters.rows, parameters.columns, parameters.inner = plan.rows, plan.columns, plan.inner
    parameters.a_offset, parameters.b_offset = a.offset, b.offset
    parameters.a_rows, parameters.a_inner = plan.left_row_stride, plan.left_inner_stride
    parameters.b_inner, parameters.b_columns = plan.right_inner_stride, plan.right_column_stride
    describe(parameters.a_batches, plan.batch_shape, plan.left_batch_strides)
    describe(parameters.b_batches, plan.batch_shape, plan.right_batch_strides)
    if shared then
        metal.dispatch("matmul_shared", { a.buffer, output.buffer }, parameters, output.count)
    else
        metal.dispatch("matmul_strided", { a.buffer, b.buffer, output.buffer }, parameters, output.count)
    end
end

local function class_parameters(source, labels, width, column_stride)
    local parameters = ffi.new("sm_metal_class")
    parameters.width, parameters.source_offset = width, source.offset
    parameters.label_offset, parameters.label_stride = labels.offset, labels.strides[1]
    parameters.words = dtype.resolve(labels.buffer.dtype).bytes / 4
    parameters.row_stride, parameters.column_stride = source.strides[1], column_stride
    return parameters
end

function ops.select_class(output, plan, inputs)
    local scores, labels = inputs[1], inputs[2]
    fp32(scores)
    if output.count == 0 then return end
    if not storage.indices_valid(labels.buffer, plan.classes, false) then
        metal.synchronize()
        for row = 0, labels.count - 1 do
            local value = labels.buffer.data[labels.offset + row * labels.strides[1]]
            assert(value >= 1 and value <= plan.classes, plan.label .. " class out of range")
        end
    end
    local parameters = class_parameters(scores, labels, plan.classes, scores.strides[2])
    metal.dispatch("select_class", { scores.buffer, labels.buffer, output.buffer }, parameters, output.count)
end

function ops.select_class_backward(output, plan, labels, gradient)
    if output.count == 0 then return end
    local parameters = class_parameters(gradient, labels, plan.classes, 0)
    metal.dispatch("select_class_backward", { gradient.buffer, labels.buffer, output.buffer }, parameters, output.count)
end

return ops
