-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local broadcast = require("snowmoon.ops.broadcast")
local cpu = require("snowmoon.backend.cpu.indexed")
local cuda = require("snowmoon.backend.cuda.indexed")
local metal = require("snowmoon.backend.metal.ops")
local rocm = require("snowmoon.backend.rocm.ops")
local gradients = require("snowmoon.ops.gradients")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function select_class_higher(g, node)
    local input, labels = unpack(node.arguments)
    local rows = labels:numel()
    return registry.call("scatter_add", tensor.full_like(input, 0, input:dtype()),
        registry.call("stack_axis", labels, 2), gradients.reshape(g, { rows, 1 }), 2)
end

local function embedding_lookup_higher(g, node)
    local plan = node.plan
    return registry.call("embedding_lookup_transpose", g, node.arguments[2],
        plan.classes, plan.width, plan.zero_padding == true)
end

local function define(name, label, by_row)
    registry.define{
        name = name, arity = 2, parameters = by_row and 0 or 1, internal = true,
        index_argument = 2, mask_argument = 2, save_inputs = { 2 }, float64 = true,
        higher_order = by_row and select_class_higher or embedding_lookup_higher,
        jvp = function(d, _, _, input, indices, padding)
            local tangent = d[1] or tensor.full_like(input, 0, input:dtype())
            if by_row then return registry.call(name, tangent, indices) end
            return registry.call(name, tangent, indices, padding)
        end,
        shape = function(inputs, zero_padding)
            local matrix, indices = inputs[1], inputs[2]
            assert(#matrix.shape == 2, label .. " expects a matrix")
            local rows, columns = unpack(matrix.shape)
            local shape = layout.copy(indices.shape)
            if by_row then
                assert(#shape == 1 and shape[1] == rows, label .. " expects one index per row")
            else
                shape[#shape + 1] = columns
            end
            return { shape = shape, by_row = by_row, label = label, zero_padding = zero_padding,
                classes = by_row and columns or rows, width = by_row and 1 or columns }
        end,
        forward = { cpu = cpu.forward, cuda = cuda.forward, metal = by_row and metal.select_class or nil,
            rocm = by_row and rocm.select_class or nil },
        backward = function(g, node)
            local source = tensor.state(node.arguments[1])
            local device = source.buffer.device
            local result = tensor.empty(source.shape, device, source.buffer.dtype)
            local target, indices, gradient = tensor.state(result), tensor.state(node.arguments[2]), tensor.state(g)
            if device == "metal" then
                metal.select_class_backward(target, node.plan, indices, gradient)
            elseif device == "rocm" then
                rocm.select_class_backward(target, node.plan, indices, gradient)
            else
                local backend = device == "cuda" and cuda or cpu
                backend.backward(target, node.plan, indices, gradient)
            end
            return result
        end,
    }
end

define("embedding_lookup", "Embedding index", false)
define("select_class", "cross_entropy target", true)

local function embedding_transpose_forward(output, plan, inputs)
    if output.count == 0 then return end
    local gradient, indices = inputs[1], inputs[2]
    local backend = output.buffer.device == "cuda" and cuda or cpu
    backend.backward(output, plan, indices, gradient)
end

local function embedding_transpose_higher(g, node)
    return registry.call("embedding_lookup", g, node.arguments[2], node.plan.zero_padding)
end

registry.define{
    name = "embedding_lookup_transpose", arity = 2, parameters = 3, internal = true,
    index_argument = 2, mask_argument = 2, save_inputs = { 2 }, float64 = true,
    jvp = function(d, _, plan, gradient, indices)
        return registry.call("embedding_lookup_transpose", d[1], indices,
            plan.classes, plan.width, plan.zero_padding)
    end,
    shape = function(inputs, classes, width, zero_padding)
        local gradient, indices = inputs[1], inputs[2]
        assert(type(classes) == "number" and classes >= 0 and classes < 2^53 and classes % 1 == 0,
            "embedding_lookup_transpose classes must be a non-negative integer")
        assert(type(width) == "number" and width >= 0 and width < 2^53 and width % 1 == 0,
            "embedding_lookup_transpose width must be a non-negative integer")
        assert(#gradient.shape == #indices.shape + 1 and gradient.shape[#gradient.shape] == width,
            "embedding_lookup_transpose gradient shape must match indices and width")
        return { shape = { classes, width }, by_row = false, label = "Embedding index",
            zero_padding = zero_padding, classes = classes, width = width }
    end,
    forward = { cpu = embedding_transpose_forward, cuda = embedding_transpose_forward },
    backward = function(g, node)
        return registry.call("embedding_lookup", g, node.arguments[2], node.plan.zero_padding), nil
    end,
    higher_order = embedding_transpose_higher,
}

local function normalize_axis(axis, rank, name)
    if type(axis) == "number" and axis < 0 and math.abs(axis) < 2^53 and axis % 1 == 0 then
        axis = rank + axis + 1
    end
    return layout.index(axis, rank, name .. " axis")
end

local function index_plan(name, values, indices, axis, strides)
    local rank = #values.shape
    axis = normalize_axis(axis, rank, name)
    assert(#indices.shape == rank, name .. " expects input and indices with the same rank")
    for dimension = 1, rank do
        assert(dimension == axis or indices.shape[dimension] <= values.shape[dimension],
            name .. " index shape exceeds input shape outside the selected axis")
    end
    local extent = values.shape[axis]
    local plan = { axis = axis, extent = extent, axis_stride = strides[axis], outer_strides = layout.copy(strides),
        error = ("%s index out of bounds on axis %d (expected 1..%.0f)"):format(name, axis, extent) }
    assert(extent > 0 or indices.count == 0, plan.error)
    plan.outer_strides[axis] = 0
    return plan
end

registry.define{
    name = "gather", arity = 2, parameters = 1, internal = true, index_argument = 2, mask_argument = 2,
    save_inputs = { 2 }, bfloat16 = true, float64 = true, integer = true, boolean = true,
    jvp = function(d, _, plan, input, indices)
        local fallback = input:dtype() == "float64" and "float64" or "float32"
        return registry.call("gather", d[1] or tensor.full_like(input, 0, fallback), indices, plan.axis)
    end,
    higher_order = function(g, node)
        local fallback = node.arguments[1]:dtype() == "float64" and "float64" or "float32"
        return registry.call("scatter_add", tensor.full_like(node.arguments[1], 0, fallback),
            node.arguments[2], g, node.plan.axis)
    end,
    shape = function(inputs, axis)
        local source, indices = inputs[1], inputs[2]
        local plan = index_plan("gather", source, indices, axis, source.strides)
        plan.shape = indices.shape
        return plan
    end,
    forward = { cpu = cpu.gather, cuda = cuda.gather },
    backward = function(g, node)
        local source, indices = node.arguments[1], tensor.state(node.arguments[2])
        local format = source:dtype() == "float64" and "float64" or "float32"
        local result = tensor.full_like(source, 0, format)
        local backend = source:device() == "cuda" and cuda or cpu
        local state = tensor.state(result)
        local plan = index_plan("gather", state, indices, node.plan.axis, state.strides)
        backend.gather_backward(state, plan, indices, tensor.state(g))
        return result
    end,
}

local function gather(input, axis, indices)
    local state = assert(tensor.state(input), "gather expects an input tensor")
    return registry.call("gather", input, indices, normalize_axis(axis, #state.shape, "gather"))
end

local function scatter_backward(gradient, node)
    local indices, source = node.arguments[2], node.arguments[3]
    local plan = node.plan
    local input_gradient, source_gradient
    if node.parents[1] then
        input_gradient = gradient
        if not plan.add then
            local format = gradient:dtype() == "float64" and "float64" or "float32"
            input_gradient = tensor.empty(plan.shape, gradient:device(), format)
            local zeros = tensor.full_like(source, 0, format)
            local backend = gradient:device() == "cuda" and cuda or cpu
            backend.scatter(tensor.state(input_gradient), plan,
                { tensor.state(gradient), tensor.state(indices), tensor.state(zeros) }, true)
        end
    end
    if node.parents[3] then source_gradient = gather(gradient, plan.axis, indices) end
    return input_gradient, nil, source_gradient
end

local function scatter_higher(g, node)
    local plan = node.plan
    local partial_input, partial_source
    local indices = node.arguments[2]
    if node.parents[1] then
        local format = g:dtype()
        local zeros = tensor.full_like(indices, 0, format)
        partial_input = registry.call("scatter", g, indices, zeros, plan.axis)
    end
    if node.parents[3] then
        partial_source = registry.call("gather", g, indices, plan.axis)
    end
    return partial_input, nil, partial_source
end

local function define_scatter(name, add)
    registry.define{
        name = name, arity = 3, parameters = 1, internal = true, index_argument = 2, mask_argument = 2,
        save_inputs = { 2 }, bfloat16 = not add, float64 = true, integer = not add, boolean = not add,
        jvp = function(d, _, plan, input, indices, source)
            local input_fallback = input:dtype() == "float64" and "float64" or "float32"
            local source_fallback = source:dtype() == "float64" and "float64" or "float32"
            return registry.call(name, d[1] or tensor.full_like(input, 0, input_fallback), indices,
                d[3] or tensor.full_like(source, 0, source_fallback), plan.axis)
        end,
        shape = function(inputs, axis)
            local target, indices, source = inputs[1], inputs[2], inputs[3]
            assert(layout.same_shape(indices.shape, source.shape), name .. " requires matching source and index shapes")
            local plan = index_plan(name, target, indices, axis, layout.contiguous(target.shape))
            plan.shape, plan.add = target.shape, add
            return plan
        end,
        forward = { cpu = cpu.scatter, cuda = cuda.scatter },
        backward = scatter_backward,
        higher_order = add and true or scatter_higher,
    }
end

define_scatter("scatter", false)
define_scatter("scatter_add", true)

local function scatter(input, axis, indices, source)
    local state = assert(tensor.state(input), "scatter expects an input tensor")
    return registry.call("scatter", input, indices, source, normalize_axis(axis, #state.shape, "scatter"))
end

local function scatter_add(input, axis, indices, source)
    local target = tensor.state(input)
    if target and target.buffer.dtype == "bfloat16" then
        local updates = tensor.state(source)
        assert(updates and updates.buffer.dtype == "bfloat16", "tensor dtypes must match")
        local normalized = normalize_axis(axis, #target.shape, "scatter_add")
        local result = registry.call("scatter_add", input:cast("float32"), indices, source:cast("float32"), normalized)
        return result:cast("bfloat16")
    end
    local state = assert(tensor.state(input), "scatter_add expects an input tensor")
    return registry.call("scatter_add", input, indices, source, normalize_axis(axis, #state.shape, "scatter_add"))
end

local function expand_if_needed(input, current, target)
    if layout.same_shape(current, target) then return input end
    return registry.call("expand", input, target)
end

local function take_along_axis(input, axis, indices)
    local source = assert(tensor.state(input), "take_along_axis expects an input tensor")
    local index = assert(tensor.state(indices), "take_along_axis expects an index tensor")
    local rank = #source.shape
    axis = normalize_axis(axis, rank, "take_along_axis")
    assert(#index.shape == rank, "take_along_axis expects input and indices with the same rank")

    local source_shape, index_shape = layout.copy(source.shape), layout.copy(index.shape)
    for dimension = 1, rank do
        if dimension ~= axis then
            local extent = broadcast.extent(source_shape[dimension], index_shape[dimension], dimension)
            source_shape[dimension], index_shape[dimension] = extent, extent
        end
    end

    return gather(expand_if_needed(input, source.shape, source_shape), axis,
        expand_if_needed(indices, index.shape, index_shape))
end

return { gather = gather, take_along_axis = take_along_axis, scatter = scatter, scatter_add = scatter_add }
