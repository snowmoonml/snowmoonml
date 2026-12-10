local backward = require("snowmoon.autograd.backward")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local function differentiate(graph, fn, ...)
    local inputs = {}
    local arity = select("#", ...)
    assert(arity > 0, "grad expects at least one tensor argument")
    for index = 1, arity do
        local state = assert(tensor.state(select(index, ...)), "grad expects tensor arguments")
        inputs[index] = tape.require_grad(tensor.alias(state, state.shape, state.strides, state.offset, state.count), true)
    end

    local result = fn(unpack(inputs))
    local state = assert(tensor.state(result), "grad expects a scalar tensor result")
    assert(state.count == 1, "grad expects a scalar tensor result")
    return tape.scope(graph, false, function()
        local accumulated = backward.run(graph, result)
        local gradients = {}
        for index, input in ipairs(inputs) do
            local gradient = accumulated[input]
            gradients[index] = gradient and gradient * 1 or tensor.full_like(input, 0, "float32")
        end
        return unpack(gradients)
    end)
end

return function(fn)
    assert(type(fn) == "function", "grad expects a function")
    return function(...)
        assert(not tape.graph().functional, "nested grad requires higher-order differentiation")
        local graph = { functional = true }
        return tape.scope(graph, true, differentiate, graph, fn, ...)
    end
end
