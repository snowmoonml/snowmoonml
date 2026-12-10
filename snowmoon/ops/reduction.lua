local layout = require("snowmoon.core.layout")

return function(input, axis, keepdim)
    assert(keepdim == nil or type(keepdim) == "boolean", "keepdim must be a boolean")
    local result, output_strides = {}, {}
    if axis == nil then
        if keepdim then
            for dimension = 1, #input.shape do
                result[dimension], output_strides[dimension] = 1, 0
            end
        end
        return {
            shape = result, output_strides = output_strides,
            reduction_shape = input.shape, reduction_strides = input.strides, reduction_count = input.count,
        }
    end

    layout.index(axis, #input.shape, "dimension")
    for dimension, extent in ipairs(input.shape) do
        if dimension ~= axis then
            result[#result + 1] = extent
            output_strides[#output_strides + 1] = input.strides[dimension]
        elseif keepdim then
            result[#result + 1] = 1
            output_strides[#output_strides + 1] = 0
        end
    end
    return {
        shape = result, output_strides = output_strides, axis = axis, keepdim = keepdim,
        reduction_shape = { input.shape[axis] }, reduction_strides = { input.strides[axis] },
        reduction_count = input.shape[axis],
    }
end
