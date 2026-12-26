-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local blas = require("snowmoon.backend.rocm.blas")
local compiler = require("snowmoon.backend.rocm.compiler")
local cpu = require("snowmoon.backend.cpu.elementwise")
local dtype = require("snowmoon.core.dtype")
local kernels = require("snowmoon.backend.rocm.kernels")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local storage = require("snowmoon.core.storage")
local tensor = require("snowmoon.core.tensor")

ffi.cdef(kernels.declarations)

local ops = {}

local function fp32(state)
    assert(state.buffer.dtype == "float32", "ROCm arithmetic requires float32 tensors")
end

local function describe(out, shape, strides)
    assert(#shape <= 16, "ROCm kernels support tensors of rank at most 16")
    out.rank = #shape
    for index, size in ipairs(shape) do
        out.shape[index - 1], out.strides[index - 1] = size, strides[index]
    end
end

function ops.copy(output, input)
    if output.count == 0 then return end
    local args = ffi.new("sm_hip_copy[1]")
    local p = args[0]
    p.count, p.bytes = output.count, dtype.resolve(output.buffer.dtype).bytes
    p.source = ffi.cast("const unsigned char *", input.buffer.data + input.offset)
    p.destination = ffi.cast("unsigned char *", output.buffer.data + output.offset)
    describe(p.input, input.shape, input.strides)
    describe(p.output, output.shape, output.strides)
    compiler.launch("sm_hip_copy_strided", output.count, args)
end

function ops.transfer(output, _, inputs)
    local source = inputs[1]
    local from, to = source.buffer.device, output.buffer.device
    assert(from == "cpu" or to == "cpu" or from == to, "transfer between accelerator devices through CPU")
    if output.count == 0 then return end
    local format = dtype.resolve(source.buffer.dtype)
    if not layout.is_contiguous(source) then
        if from == "cpu" then
            local data = memory.allocate(source.count, format, "cpu")
            cpu.pack(data, source)
            memory.copy(output.buffer.data, to, data, from, source.count * format.bytes, data)
            source = nil
        else
            local packed = tensor.state(tensor.empty(source.shape, from, format.name))
            ops.copy(packed, source)
            source = packed
        end
    end
    if source then
        memory.copy(output.buffer.data, to, source.buffer.data + source.offset, from, source.count * format.bytes, source)
    end
    local labels = inputs[1].buffer
    if labels.index_version == storage.version(labels) then
        storage.record_index_bounds(output.buffer, labels.has_padding and 0 or 1, labels.index_limit)
    end
end

function ops.pointwise(name)
    local code = kernels.codes[name]
    if code == nil then return end
    return function(output, plan, inputs)
        fp32(output)
        if output.count == 0 then return end
        local args = ffi.new("sm_hip_pointwise[1]")
        local p = args[0]
        p.count, p.output, p.operation = output.count, output.buffer.data, code
        for index, state in ipairs(inputs) do
            local operand = p.inputs[index - 1]
            if state.buffer then
                if name == "where" and index == 1 and state.buffer.dtype == "bool" then
                    operand.boolean = 1
                else
                    fp32(state)
                end
                operand.data = state.buffer.data + state.offset
                describe(operand.layout, plan.shape, plan.input_strides[index])
            else
                operand.scalar = state.scalar
            end
        end
        compiler.launch("sm_hip_elementwise", output.count, args)
    end
end

function ops.reduction(operation)
    return function(output, plan, inputs)
        local input = inputs[1]
        fp32(input)
        if output.count == 0 then return end
        local args = ffi.new("sm_hip_reduce[1]")
        local p = args[0]
        p.operation, p.count, p.width = operation, output.count, plan.reduction_count
        p.source = input.count > 0 and input.buffer.data + input.offset or nil
        p.destination = output.buffer.data
        if plan.indices then p.index_bytes = dtype.resolve(output.buffer.dtype).bytes else fp32(output) end
        describe(p.groups, plan.shape, plan.output_strides)
        describe(p.reduce, plan.reduction_shape, plan.reduction_strides)
        compiler.launch("sm_hip_reduce_values", output.count, args, true)
    end
end

function ops.matmul(output, plan, inputs)
    local a, b = inputs[1], inputs[2]
    fp32(a)
    fp32(b)
    if output.count == 0 then return end
    if plan.inner == 0 then
        memory.zero(output.buffer.data, "rocm", output.count * 4)
        return
    end
    if blas(output, plan, a, b) then return end

    local args = ffi.new("sm_hip_matmul[1]")
    local p = args[0]
    p.count, p.rows, p.inner, p.columns = output.count, plan.rows, plan.inner, plan.columns
    p.lhs, p.rhs, p.output = a.buffer.data + a.offset, b.buffer.data + b.offset, output.buffer.data
    p.lhs_row, p.lhs_inner = plan.left_row_stride, plan.left_inner_stride
    p.rhs_inner, p.rhs_column = plan.right_inner_stride, plan.right_column_stride
    describe(p.lhs_batches, plan.batch_shape, plan.left_batch_strides)
    describe(p.rhs_batches, plan.batch_shape, plan.right_batch_strides)
    compiler.launch("sm_hip_matmul_strided", output.count, args)
end

local function validate_labels(labels, plan)
    if storage.indices_valid(labels.buffer, plan.classes, false) then return end
    local host = tensor.state(tensor.empty(labels.shape, "cpu", labels.buffer.dtype))
    ops.transfer(host, nil, { labels })
    for index = 0, host.count - 1 do
        local label = host.buffer.data[index]
        assert(label >= 1 and label <= plan.classes, plan.label .. " class out of range")
    end
end

local function classes(output, plan, source, labels, backward)
    fp32(source)
    if output.count == 0 then return end
    validate_labels(labels, plan)
    local args = ffi.new("sm_hip_class[1]")
    local p = args[0]
    p.count, p.width, p.backward = output.count, plan.classes, backward and 1 or 0
    p.source, p.labels = source.buffer.data + source.offset, labels.buffer.data + labels.offset
    p.output, p.index_bytes = output.buffer.data, dtype.resolve(labels.buffer.dtype).bytes
    p.row_stride, p.column_stride, p.index_stride = source.strides[1], source.strides[2] or 0, labels.strides[1]
    compiler.launch("sm_hip_select_class", output.count, args)
end

function ops.select_class(output, plan, inputs)
    classes(output, plan, inputs[1], inputs[2], false)
end

function ops.select_class_backward(output, plan, labels, gradient)
    classes(output, plan, gradient, labels, true)
end

return ops
