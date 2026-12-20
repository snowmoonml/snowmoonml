local broadcast = require("snowmoon.ops.broadcast")
local cpu = require("snowmoon.backend.cpu.elementwise")
local cuda = require("snowmoon.backend.cuda.elementwise")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function silu(input)
    if input >= 0 then return input / (1 + math.exp(-input)) end
    -- Multiply by the input before the second factor to preserve the negative tail.
    local half = math.exp(input / 2)
    return (input * half) * half / (1 + half * half)
end

local function backward(gradient, input)
    if input >= 0 then
        local exponential = math.exp(-input)
        local denominator = 1 + exponential
        return gradient * ((1 + input * exponential / denominator) / denominator)
    end
    local half = math.exp(input / 2)
    local denominator = 1 + half * half
    return gradient * (((1 + input / denominator) * half) * half / denominator)
end

registry.define{
    name = "silu_backward", arity = 2, internal = true, shape = broadcast.shape,
    forward = { cpu = cpu.binary(backward), cuda = cuda.operation("silu_backward") },
}

registry.define{
    name = "silu", arity = 1, internal = true, shape = broadcast.shape,
    forward = { cpu = cpu.unary(silu), cuda = cuda.operation("silu") },
    pointwise = silu,
    save_inputs = { 1 },
    backward = function(gradient, node)
        return registry.call("silu_backward", gradient, node.arguments[1])
    end,
}

return function(input)
    local state = tensor.state(input)
    local format = state and state.buffer.dtype
    assert(format == "float32" or format == "bfloat16", "SiLU expects a float32 or bfloat16 tensor")
    if format == "bfloat16" then
        return registry.call("silu", input:cast("float32")):cast("bfloat16")
    end
    return registry.call("silu", input)
end
