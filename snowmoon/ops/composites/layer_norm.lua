local cuda = require("snowmoon.backend.cuda.layer_norm")
local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

registry.define{
    name = "layer_norm_rows", arity = 1, parameters = 1, internal = true,
    shape = function(inputs, epsilon)
        local shape = inputs[1].shape
        return { shape = shape, width = shape[#shape], epsilon = epsilon }
    end,
    forward = { cuda = cuda.forward },
    backward = function(gradient, node)
        local result = tensor.empty(node.plan.shape, "cuda", "float32")
        cuda.backward(tensor.state(result), node.plan, tensor.state(gradient))
        return result
    end,
}

return function(input, axis, width, epsilon)
    local state = tensor.state(input)
    -- The CUDA kernel reserves shared space for rows up to 128 elements wide.
    if state.buffer.device == "cuda" and state.buffer.dtype == "float32"
        and axis > 0 and axis <= 2 and state.count > 0 and width <= 128
        and not capture.current() and layout.is_contiguous(state) then
        return registry.call("layer_norm_rows", input, epsilon)
    end
    local centered = input - input:sum(axis, true) / width
    local variance = (centered * centered):sum(axis, true) / width
    return centered / (variance + epsilon):sqrt()
end
