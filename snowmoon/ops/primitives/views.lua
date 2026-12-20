local broadcast = require("snowmoon.ops.broadcast")
local gradients = require("snowmoon.ops.gradients")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function alias(input, plan)
    return tensor.alias(input, plan.shape, plan.strides, plan.offset, plan.count)
end

local function register(name, parameters, shape, backward, accumulate_gradient)
    registry.define{
        name = name,
        arity = 1,
        parameters = parameters,
        shape = shape,
        backward = backward,
        accumulate_gradient = accumulate_gradient,
        forward = { cpu = alias, cuda = alias },
        view = true,
        bfloat16 = true,
        integer = true,
        boolean = true,
    }
end

register("reshape", 1, function(inputs, shape)
    local input = inputs[1]
    layout.dense_length(shape, "shape")
    shape = layout.copy(shape)
    local strides, count = layout.contiguous(shape)
    assert(count == input.count, "reshape must preserve the element count")
    assert(layout.is_contiguous(input), "reshape requires contiguous storage")
    return { shape = shape, strides = strides, offset = input.offset, count = count }
end, function(g, node)
    return gradients.reshape(g, node.arguments[1]:shape())
end)

local function permutation(input, axes)
    local rank = #input.shape
    assert(layout.dense_length(axes, "axes") == rank, "permute needs one axis per dimension")
    local shape, strides, inverse = {}, {}, {}
    for index, axis in ipairs(axes) do
        layout.index(axis, rank, "dimension")
        assert(not inverse[axis], "permute axes must be unique")
        inverse[axis] = index
        shape[index], strides[index] = input.shape[axis], input.strides[axis]
    end
    return { shape = shape, strides = strides, offset = input.offset, count = input.count, inverse = inverse }
end

local function undo_permutation(g, node)
    return g:permute(node.plan.inverse)
end

register("permute", 1, function(inputs, axes)
    return permutation(inputs[1], axes)
end, undo_permutation)

register("transpose", 2, function(inputs, first, second)
    local input = inputs[1]
    local rank = #input.shape
    layout.index(first, rank, "dimension")
    layout.index(second, rank, "dimension")
    local axes = {}
    for axis = 1, rank do
        axes[axis] = axis
    end
    axes[first], axes[second] = second, first
    return permutation(input, axes)
end, undo_permutation)

local function add_selected_gradient(g, node, destination)
    local result = destination or tensor.full_like(node.arguments[1], 0, g:dtype())
    registry.add_gradient_slice(result:select(node.plan.axis, node.plan.index), g)
    return result
end

register("select", 2, function(inputs, axis, index)
    local input = inputs[1]
    layout.index(axis, #input.shape, "dimension")
    local extent = input.shape[axis]
    layout.index(index, extent, "index")
    local shape, strides = layout.copy(input.shape), layout.copy(input.strides)
    table.remove(shape, axis)
    table.remove(strides, axis)
    local offset = input.offset + (index - 1) * input.strides[axis]
    return { shape = shape, strides = strides, offset = offset, count = input.count / extent, axis = axis, index = index }
end, function(g, node)
    return add_selected_gradient(g, node)
end, add_selected_gradient)

register("slice", 4, function(inputs, axis, first, last, step)
    local input = inputs[1]
    layout.index(axis, #input.shape, "dimension")
    local extent = input.shape[axis]
    first = first == nil and 1 or first
    last = last == nil and extent or last
    step = step == nil and 1 or step
    layout.index(first, extent + 1, "first index")
    assert(type(last) == "number" and last >= 0 and last <= extent and last % 1 == 0,
        "last index out of range")
    layout.index(step, 2^53 - 1, "slice step")

    local shape, strides = layout.copy(input.shape), layout.copy(input.strides)
    shape[axis] = math.max(0, math.floor((last - first) / step) + 1)
    if shape[axis] > 1 then
        strides[axis] = strides[axis] * step
    end
    local _, count = layout.contiguous(shape)
    local offset = count == 0 and input.offset or input.offset + (first - 1) * input.strides[axis]
    return { shape = shape, strides = strides, offset = offset, count = count, axis = axis,
        first = first, last = last, step = step }
end, function(g, node)
    local result = tensor.full_like(node.arguments[1], 0, g:dtype())
    local plan = node.plan
    result:slice(plan.axis, plan.first, plan.last, plan.step):add_(g)
    return result
end)

register("expand", 1, function(inputs, shape)
    local input = inputs[1]
    layout.dense_length(shape, "shape")
    shape = layout.copy(shape)
    local _, count = layout.contiguous(shape)
    local strides = broadcast.to(input, shape)
    return { shape = shape, strides = strides, offset = input.offset, count = count }
end, function(g) return g end)
