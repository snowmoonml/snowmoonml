local capture = require("snowmoon.core.capture")
local cuda = require("snowmoon.backend.cuda.gelu")
local gelu = require("snowmoon.ops.composites.gelu")
local layout = require("snowmoon.core.layout")
local policy = require("snowmoon.autograd.remat_policy")
local precision = require("snowmoon.core.precision")
local registry = require("snowmoon.ops.registry")
local remat = require("snowmoon.autograd.remat")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local function activate(input)
    return gelu(input, "none")
end

local function cuda_activation(workspace, input)
    local state = tensor.state(input)
    local scratch = workspace and workspace.gelu
    if not scratch or not layout.same_shape(tensor.state(scratch).shape, state.shape) then
        scratch = tensor.empty(state.shape, "cuda", "float32")
        if workspace then workspace.gelu = scratch end
    end
    -- Both GELU and matmul submit to the same stream. Only the projection leaves this function.
    cuda.forward(tensor.state(scratch), nil, { state })
    return scratch
end

local function projected(input, weight, native, workspace)
    local value = native and cuda_activation(workspace, input) or activate(input)
    return value:matmul(weight:transpose(1, 2))
end

local function gradients(gradient, node)
    local input, weight = unpack(node.arguments)
    local plan = node.plan
    local activation_gradient = node.parents[1] and gradient:matmul(weight)
    local input_gradient, activation
    if plan.native then
        if node.parents[2] then activation = cuda_activation(plan.workspace, input) end
        if activation_gradient then
            input_gradient = tensor.empty(tensor.state(input).shape, "cuda", "float32")
            cuda.backward(tensor.state(input_gradient), tensor.state(input), tensor.state(activation_gradient))
        end
    elseif activation_gradient then
        local partials
        activation, partials = remat.differentiate(activate, { input }, node.parents, 1, activation_gradient, plan.modes)
        input_gradient = partials[1]
    elseif node.parents[2] then
        activation = activate(input)
    end
    local weight_gradient = node.parents[2] and activation:transpose(1, 2):matmul(gradient):transpose(1, 2)
    return input_gradient, weight_gradient
end

local definition = { name = "gelu_linear", save_inputs = { 1, 2 }, backward = gradients }

return function(input, weight, bias)
    local x, w = tensor.state(input), tensor.state(weight)
    local result
    if x and w and #x.shape == 2 and #w.shape == 2 and x.count > 0
        and x.buffer.dtype == "float32" and w.buffer.dtype == "float32" and x.buffer.device == w.buffer.device
        and (x.buffer.device == "cpu" or layout.is_contiguous(x))
        and not capture.current() and not replay.current() and tape.recording() and not registry.higher_order()
        and precision.get("autocast") == "float32" and (tape.requires_grad(input) or tape.requires_grad(weight)) then
        local selected, workspace = policy.select("gelu", x.count * 4, true)
        if selected then
            local native = x.buffer.device == "cuda"
            result = tape.no_grad(projected, input, weight, native, workspace)
            tape.record(definition, 2, result, { native = native, workspace = workspace, modes = precision.modes() },
                input, weight)
        end
    end
    result = result or projected(input, weight)
    return bias and result + bias or result
end
