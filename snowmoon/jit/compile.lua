local capture = require("snowmoon.core.capture")
local fusion = require("snowmoon.jit.fusion")
local capture_graph = require("snowmoon.jit.trace")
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

local function records_gradients(values)
    if tape.recording() then
        for _, value in ipairs(values) do
            if tape.tracks(value) then return true end
        end
    end
    return false
end

local function replay(graph, values)
    local regions = not registry.forward_active() and not records_gradients(values) and graph.regions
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
            if node.extension then
                values[graph.inputs + index] = registry.replay_extension(node.name, node.extension, unpack(args, 1, node.count))
            else
                values[graph.inputs + index] = registry.call(node.name, unpack(args, 1, node.count))
            end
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
        graph.regions = fusion(graph)
        local function save(...)
            if keys[next_slot] then cache[keys[next_slot]] = nil end
            cache[key], keys[next_slot] = graph, key
            next_slot = next_slot % cache_limit + 1
            return ...
        end
        return save(replay(graph, inputs))
    end
end
