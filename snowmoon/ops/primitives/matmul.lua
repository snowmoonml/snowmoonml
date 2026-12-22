-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local broadcast = require("snowmoon.ops.broadcast")
local forward = require("snowmoon.backend.cpu.matmul")
local cuda = require("snowmoon.backend.cuda.matmul")
local metal = require("snowmoon.backend.metal.ops")
local rocm = require("snowmoon.backend.rocm.ops")
local dtype = require("snowmoon.core.dtype")
local gradients = require("snowmoon.ops.gradients")
local layout = require("snowmoon.core.layout")
local matrix_layout = require("snowmoon.backend.blas_layout")
local precision = require("snowmoon.core.precision")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function batch_axes(input)
    local shape, strides = {}, {}
    for axis = 1, #input.shape - 2 do
        shape[axis], strides[axis] = input.shape[axis], input.strides[axis]
    end
    return { shape = shape, strides = strides }
end

local function shape(inputs)
    local left, right = inputs[1], inputs[2]
    local left_rank, right_rank = #left.shape, #right.shape
    assert(left_rank >= 1 and right_rank >= 1, "matmul requires tensors with at least one dimension")
    local rows = left.shape[left_rank - 1] or 1
    local inner = left.shape[left_rank]
    local right_inner_axis = math.max(1, right_rank - 1)
    local columns = right_rank == 1 and 1 or right.shape[right_rank]
    assert(inner == right.shape[right_inner_axis], "matmul inner dimensions must match")

    local batch = broadcast.shape({ batch_axes(left), batch_axes(right) })
    local _, batches = layout.contiguous(batch.shape)
    local output = layout.copy(batch.shape)
    if left_rank > 1 then
        output[#output + 1] = rows
    end
    if right_rank > 1 then
        output[#output + 1] = columns
    end
    local round_operand
    if left.buffer.device == "cuda" and left.buffer.dtype ~= right.buffer.dtype
        and precision.get("autocast") == "bfloat16" and precision.get("matmul") == "bfloat16" then
        round_operand = left.buffer.dtype == "float32" and 1 or 2
    end
    return {
        shape = output, dtype = left.buffer.dtype == "float64" and "float64" or "float32",
        round_operand = round_operand,
        batches = batches,
        batch_shape = batch.shape,
        left_batch_strides = batch.input_strides[1],
        right_batch_strides = batch.input_strides[2],
        rows = rows, inner = inner, columns = columns,
        left_row_stride = left.strides[left_rank - 1] or 0,
        left_inner_stride = left.strides[left_rank],
        right_inner_stride = right.strides[right_inner_axis],
        right_column_stride = right_rank == 1 and 0 or right.strides[right_rank],
    }
end

local function gradient_operand(value, rounded)
    if rounded then return value:cast("bfloat16") end
    return value
end

local function widen(value)
    return dtype.is_narrow_float(value:dtype()) and value:cast("float32") or value
end

local function can_use_narrow_gradient(a, b)
    local left, right = tensor.state(a), tensor.state(b)
    if #left.shape ~= 2 or #right.shape ~= 2 then return false end
    if left.offset % 4 ~= 0 or right.offset % 4 ~= 0
        or left.shape[1] % 8 ~= 0 or left.shape[2] % 8 ~= 0 or right.shape[2] % 8 ~= 0 then return false end
    local _, lda = matrix_layout(left.shape[1], left.shape[2], left.strides[1], left.strides[2])
    local _, ldb = matrix_layout(right.shape[1], right.shape[2], right.strides[1], right.strides[2])
    return lda and ldb and lda % 4 == 0 and ldb % 4 == 0
end

local function narrow_gradient_shape(inputs)
    local plan = shape(inputs)
    plan.round_operand = inputs[1].buffer.dtype == "float32" and 1 or 2
    return plan
end

registry.define{
    name = "matmul_gradient_mixed", arity = 2, internal = true, bfloat16 = true, mixed_dtypes = true,
    shape = narrow_gradient_shape, forward = { cuda = cuda.forward },
}

local function gradient_matmul(a, b, float16)
    if float16 and not registry.higher_order() then
        if a:dtype() ~= "float16" then a = a:cast("float16") end
        if b:dtype() ~= "float16" then b = b:cast("float16") end
        return a:matmul(b)
    end
    if a:device() == "cuda" and a:dtype() ~= b:dtype()
        and not float16 and precision.get("matmul") == "bfloat16" and not registry.higher_order()
        and can_use_narrow_gradient(a, b) then
        return registry.call("matmul_gradient_mixed", a, b)
    end
    return widen(a):matmul(widen(b))
end

local function backward(g, node)
    local a, b = unpack(node.arguments)
    local float16 = a:dtype() == "float16"
    local a_shape, b_shape = a:shape(), b:shape()
    local a_rank, b_rank = #a_shape, #b_shape
    local left_vector, right_vector = a_rank == 1, b_rank == 1
    local rows, inner, columns = node.plan.rows, node.plan.inner, node.plan.columns
    if left_vector or right_vector then
        local shape = layout.copy(node.plan.batch_shape)
        shape[#shape + 1] = rows
        shape[#shape + 1] = columns
        g = gradients.reshape(g, shape)
    end

    local left, right
    if node.parents[1] then
        b = gradient_operand(b, node.plan.round_operand == 2)
        local matrix = right_vector and gradients.reshape(b:dtype() == "bfloat16" and widen(b) or b, { inner, 1 }) or b
        local rank = #matrix:shape()
        left = gradient_matmul(g, matrix:transpose(rank - 1, rank), float16)
        if left_vector then
            left = gradients.reshape(gradients.to_shape(left, { 1, inner }), a_shape)
        end
    end
    if node.parents[2] then
        a = gradient_operand(a, node.plan.round_operand == 1)
        local matrix = left_vector and gradients.reshape(a:dtype() == "bfloat16" and widen(a) or a, { 1, inner }) or a
        local rank = #matrix:shape()
        right = gradient_matmul(matrix:transpose(rank - 1, rank), g, float16)
        if right_vector then
            right = gradients.reshape(gradients.to_shape(right, { inner, 1 }), b_shape)
        end
    end
    return left, right
end

registry.define{
    name = "matmul", arity = 2, bfloat16 = true, float16 = true, float64 = true, autocast_matmul = true,
    shape = shape, forward = { cpu = forward, cuda = cuda.forward, metal = metal.matmul, rocm = rocm.matmul },
    save_inputs = gradients.save_other, backward = backward, higher_order = true,
    jvp = function(d, _, _, a, b)
        local left = d[1] and d[1]:matmul(b)
        local right = d[2] and a:matmul(d[2])
        return left and right and left + right or left or right
    end,
}

return shape
