local broadcast = require("snowmoon.ops.broadcast")
local forward = require("snowmoon.backend.cpu.matmul")
local cuda = require("snowmoon.backend.cuda.matmul")
local gradients = require("snowmoon.ops.gradients")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")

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
    return {
        shape = output, dtype = "float32",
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

local function gradient_operand(value)
    return value:dtype() == "float32" and value or value:cast("float32")
end

local function backward(g, node)
    local a, b = unpack(node.arguments)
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
        b = gradient_operand(b)
        local matrix = right_vector and gradients.reshape(b, { inner, 1 }) or b
        local rank = #matrix:shape()
        left = g:matmul(matrix:transpose(rank - 1, rank))
        if left_vector then
            left = gradients.reshape(gradients.to_shape(left, { 1, inner }), a_shape)
        end
    end
    if node.parents[2] then
        a = gradient_operand(a)
        local matrix = left_vector and gradients.reshape(a, { 1, inner }) or a
        local rank = #matrix:shape()
        right = matrix:transpose(rank - 1, rank):matmul(g)
        if right_vector then
            right = gradients.reshape(gradients.to_shape(right, { inner, 1 }), b_shape)
        end
    end
    return left, right
end

registry.define{
    name = "matmul", arity = 2, bfloat16 = true, autocast_matmul = true,
    shape = shape, forward = { cpu = forward, cuda = cuda.forward },
    save_inputs = gradients.save_other, backward = backward, higher_order = true,
    jvp = function(d, _, _, a, b)
        local left = d[1] and d[1]:matmul(b)
        local right = d[2] and a:matmul(d[2])
        return left and right and left + right or left or right
    end,
}

return shape
