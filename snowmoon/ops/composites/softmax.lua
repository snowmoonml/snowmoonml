local cpu = require("snowmoon.backend.cpu.softmax")
local cuda = require("snowmoon.backend.cuda.softmax")
local layout = require("snowmoon.core.layout")
local reduction = require("snowmoon.ops.reduction")
local registry = require("snowmoon.ops.registry")

local function default_axis(rank, axis)
    if axis == nil and rank > 0 then
        return rank
    end
    return axis
end

local function shape(inputs, axis)
    local input = inputs[1]
    axis = default_axis(#input.shape, axis)
    local groups = reduction(input, axis)
    assert(groups.reduction_count > 0, "softmax requires a non-empty reduction dimension")
    local strides = layout.contiguous(input.shape)
    return {
        shape = input.shape, groups = groups.shape, group_strides = groups.output_strides,
        width = groups.reduction_count, input_stride = axis and input.strides[axis] or 0,
        output_stride = axis and strides[axis] or 1,
    }
end

local function reference(input, axis)
    axis = default_axis(#input:shape(), axis)
    local weights = (input - input:max(axis, true)):exp()
    return weights / weights:sum(axis, true)
end

registry.define{
    name = "softmax", arity = 1, parameters = 1, internal = true,
    shape = shape, forward = { cpu = cpu, cuda = cuda }, reference = reference,
}

return function(input, axis)
    return registry.call("softmax", input, axis)
end
