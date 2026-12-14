local gradients = require("snowmoon.ops.gradients")
local layout = require("snowmoon.core.layout")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local backward = {}

local function topological_order(graph, result)
    local order, seen, stack = {}, {}, { { value = result } }
    while #stack > 0 do
        local frame = stack[#stack]
        local value = frame.value
        if frame.expanded then
            order[#order + 1] = value
            stack[#stack] = nil
        elseif seen[value] then
            stack[#stack] = nil
        else
            seen[value], frame.expanded = true, true
            local node = tape.node(graph, value)
            if node then
                for index = node.definition.arity, 1, -1 do
                    local parent = node.parents[index]
                    if parent then
                        stack[#stack + 1] = { value = parent }
                    end
                end
            end
        end
    end
    return order
end

local function verify_version(name, label, value, expected)
    local actual = tensor.state(value).buffer.version
    if actual ~= expected then
        error(("%s saved %s was modified in place (expected version %s, got %s)")
            :format(name, label, expected, actual), 0)
    end
end

local function seed_gradient(value, seed)
    local result = assert(tensor.state(value), "backward expects a tensor result")
    if seed == nil then
        assert(result.count == 1, "a result with multiple or zero elements needs an explicit gradient")
        return tensor.full_like(value, 1, "float32")
    end
    local source = assert(tensor.state(seed), "backward gradient must be a tensor")
    assert(layout.same_shape(source.shape, result.shape), "backward gradient must match the result shape")
    assert(source.buffer.device == result.buffer.device and source.buffer.dtype == "float32",
        "backward gradient must be float32 on the result device")
    return seed
end

local function collection_indices(size, fractions)
    local indices = {}
    for _, fraction in ipairs(fractions) do
        assert(fraction > 0 and fraction < 1, "backward collection fraction must be between zero and one")
        indices[size + 1 - math.max(1, math.floor(size * fraction))] = true
    end
    return indices
end

function backward.run(graph, result, seed, collect, fractions)
    local accumulated = { [result] = seed_gradient(result, seed) }
    local owned = {}
    local order = topological_order(graph, result)
    local scheduled = collect and fractions and collection_indices(#order, fractions)
    local midpoint = collect and not scheduled and math.floor(#order / 2)
    local single_use = graph.single_use
    if single_use then graph.consumed = true end
    for index = #order, 1, -1 do
        local value = order[index]
        local node, gradient = tape.node(graph, value), accumulated[value]
        if node and gradient then
            -- All consumers have run. Keep the gradient alive only through this rule.
            accumulated[value] = nil
            owned[value] = nil
            local definition = node.definition
            for slot, expected in pairs(node.saved) do
                verify_version(definition.name, "input " .. slot, node.arguments[slot], expected)
            end
            if node.output_version then
                verify_version(definition.name, "output", value, node.output_version)
            end
            local accumulate = definition.accumulate_gradient
            local input = accumulate and node.parents[1]
            if input and (owned[input] or not accumulated[input]) then
                -- A unary scatter rule can write into a buffer only it has created.
                accumulated[input] = accumulate(gradient, node, accumulated[input])
                owned[input] = true
            else
                local partials = { definition.backward(gradient, node, value) }
                for slot = 1, definition.arity do
                    local parent = node.parents[slot]
                    if parent then
                        local partial = assert(partials[slot], "missing backward result for " .. definition.name)
                        partial = gradients.to_shape(partial, tensor.state(parent).shape)
                        local previous = accumulated[parent]
                        accumulated[parent] = previous and previous + partial or partial
                        owned[parent] = nil
                    end
                end
            end
        end
        if single_use then
            if node then tape.discard_node(graph, value) end
            order[index] = nil
        end
        if index == midpoint or (scheduled and scheduled[index]) then collect() end
    end
    return accumulated
end

local function publish(graph, result, seed, collect, fractions)
    local accumulated = backward.run(graph, result, seed, collect, fractions)
    local updates = {}
    for value, gradient in pairs(accumulated) do
        if tape.is_leaf(graph, value) then
            local previous = rawget(value, "grad")
            if previous ~= nil then
                local state = assert(tensor.state(previous), "existing .grad must be a tensor")
                assert(layout.same_shape(state.shape, tensor.state(value).shape), "existing .grad has the wrong shape")
                updates[value] = previous + gradient
            else
                -- Each leaf owns its gradient even when several edges share the seed.
                updates[value] = gradient * 1
            end
        end
    end
    for value, gradient in pairs(updates) do
        rawset(value, "grad", gradient)
    end
end

function backward.apply_with_collections(result, seed, collect, fractions)
    local graph = tape.graph()
    assert(not graph.consumed, "single-use graph was already consumed")
    assert(tape.requires_grad(result), "backward requires a result that tracks gradients")
    tape.scope(graph, false, publish, graph, result, seed, collect, fractions)
end

function backward.apply_with_midpoint(result, seed, collect)
    backward.apply_with_collections(result, seed, collect)
end

function backward.apply(result, seed)
    backward.apply_with_midpoint(result, seed)
end

return backward
