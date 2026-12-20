local capture = require("snowmoon.core.capture")
local fusion = require("snowmoon.jit.fusion")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local replay_guard = require("snowmoon.core.replay")
local registry = require("snowmoon.ops.registry")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local cache_limit = 16

local function signature(inputs, count)
    assert(count > 0, "sm.jit expects tensor arguments")
    local parts, aliases = {}, {}
    for index = 1, count do
        local input = inputs[index]
        local state = assert(tensor.state(input), "sm.jit expects tensor arguments")
        local buffer = state.buffer
        assert(not buffer.symbolic, "sm.jit expects concrete inputs")
        aliases[input] = aliases[input] or index
        parts[#parts + 1] = ("%d:%s:%s"):format(aliases[input], buffer.device, buffer.dtype)
        for axis, extent in ipairs(state.shape) do
            parts[#parts + 1] = ("/%.0f:%.0f"):format(extent, state.strides[axis])
        end
        parts[#parts + 1] = ";"
    end
    return table.concat(parts)
end

local function capture_graph(fn, inputs)
    local slots, proxies, inputs_seen = {}, {}, {}
    for index, value in ipairs(inputs) do
        local state = tensor.state(value)
        local proxy = inputs_seen[value]
        if not proxy then
            proxy = tensor.symbolic(state.shape, state.buffer.device, state.buffer.dtype, state.strides, state.count)
            slots[proxy], inputs_seen[value] = index, proxy
        end
        proxies[index] = proxy
    end

    local nodes = {}
    local function record(name, output, ...)
        local count = select("#", ...)
        local args, refs = {}, {}
        local pointwise = registry.pointwise(name)
        for index = 1, count do
            local value = select(index, ...)
            if type(value) == "table" then
                local slot = slots[value]
                if slot then
                    refs[index] = slot
                    if tensor.state(value).buffer.dtype == "bool" then pointwise = nil end
                else
                    assert(not tensor.state(value), "pass external tensors as sm.jit arguments")
                    layout.dense_length(value, "sm.jit literal array")
                    args[index] = layout.copy(value)
                end
            else
                args[index] = value
            end
        end
        local state = tensor.state(output)
        nodes[#nodes + 1] = { name = name, count = count, args = args, refs = refs, shape = state.shape,
            device = state.buffer.device, dtype = state.buffer.dtype, pointwise = pointwise }
        slots[output] = #inputs + #nodes
    end

    local function outputs(...)
        local count = select("#", ...)
        assert(count > 0, "sm.jit functions must return tensors")
        local result = {}
        for index = 1, count do
            result[index] = assert(slots[select(index, ...)], "sm.jit functions must return captured tensors")
        end
        return result
    end

    local graph = { nodes = nodes, inputs = #inputs, outputs = outputs(capture.run(record, fn, unpack(proxies))) }
    graph.regions = fusion(graph)
    return graph
end

local function records_gradients(values)
    if tape.recording() then
        for _, value in ipairs(values) do
            if tape.requires_grad(value) then return true end
        end
    end
    return false
end

local function replay(graph, values)
    local regions = not records_gradients(values) and graph.regions
    local args, index = {}, 1
    while index <= #graph.nodes do
        local region = regions and regions[index]
        if region then
            values[graph.inputs + region.last] = region.run(values)
            index = region.last + 1
        else
            local node = graph.nodes[index]
            for slot = 1, node.count do
                local ref = node.refs[slot]
                args[slot] = ref and values[ref] or node.args[slot]
            end
            values[graph.inputs + index] = registry.call(node.name, unpack(args, 1, node.count))
            index = index + 1
        end
    end
    local outputs = {}
    for index, slot in ipairs(graph.outputs) do outputs[index] = values[slot] end
    return unpack(outputs)
end

return function(fn)
    assert(type(fn) == "function", "sm.jit expects a function")
    local cache, keys, next_slot = {}, {}, 1
    return function(...)
        capture.require_eager("calling sm.jit")
        replay_guard.reject("calling sm.jit")
        assert(precision.get("autocast") == "float32", "BF16 autocast is currently eager-only")
        local inputs = { ... }
        local key = signature(inputs, select("#", ...))
        local graph = cache[key]
        if graph then
            return replay(graph, inputs)
        end
        graph = capture_graph(fn, inputs)
        local function save(...)
            if keys[next_slot] then cache[keys[next_slot]] = nil end
            cache[key], keys[next_slot] = graph, key
            next_slot = next_slot % cache_limit + 1
            return ...
        end
        return save(replay(graph, inputs))
    end
end
