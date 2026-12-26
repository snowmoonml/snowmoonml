-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.jit.execute")
local fusion = require("snowmoon.jit.fusion")
local capture_graph = require("snowmoon.jit.trace")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local prng = require("snowmoon.core.prng")
local replay_guard = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")
local registry = require("snowmoon.jit.registry")

local cache_limit = 16

local function signature(inputs, count)
    local parts, aliases = {}, {}
    for index = 1, count do
        local input = inputs[index]
        local state = tensor.state(input)
        assert(state or prng.is_key(input), "sm.jit expects tensor arguments or immutable random keys")
        aliases[input] = aliases[input] or index
        if state then
            local buffer = state.buffer
            assert(not buffer.symbolic, "sm.jit expects concrete inputs")
            parts[#parts + 1] = ("%d:%s:%s"):format(aliases[input], buffer.device, buffer.dtype)
            for axis, extent in ipairs(state.shape) do
                parts[#parts + 1] = ("/%.0f:%.0f"):format(extent, state.strides[axis])
            end
        else
            assert(not prng.is_symbolic_key(input), "sm.jit expects concrete random keys")
            parts[#parts + 1] = ("%d:key"):format(aliases[input])
        end
        parts[#parts + 1] = ";"
    end
    return table.concat(parts), aliases
end

return function(fn, options)
    local module = type(fn) == "table" and type(fn._jit_state) == "function"
    assert(module or type(fn) == "function", "sm.jit expects a function or module")
    assert(module or options == nil, "sm.jit options require a module")
    if options ~= nil then
        fn:_jit_state(options)
        options = { training = options.training }
    end
    local cache, keys, next_slot = {}, {}, 1
    local previous_guards = {}
    local info = { module = module }
    local compiled
    compiled = function(...)
        capture.require_eager("calling sm.jit")
        replay_guard.reject("calling sm.jit")
        assert(precision.get("autocast") == "float32", "BF16 autocast is currently eager-only")
        local inputs = { ... }
        local count = select("#", ...)
        local callable, mode_key = fn, ""
        local arity = count
        if module then
            local state, modes, guards, forward = fn:_jit_state(options)
            if not layout.same_shape(previous_guards, guards) then
                cache, keys, next_slot, previous_guards = {}, {}, 1, guards
            end
            for index, value in ipairs(state) do inputs[count + index] = value end
            arity, mode_key = count + #state, modes .. ":" .. count .. ":"
            callable = function(...) return forward(count, ...) end
        end
        local specialization, aliases = signature(inputs, arity)
        local key = mode_key .. specialization
        local entry = cache[key]
        local function completed(...)
            if cache[key] == nil then
                if keys[next_slot] then cache[keys[next_slot]] = nil end
                cache[key], keys[next_slot] = entry, key
                next_slot = next_slot % cache_limit + 1
            end
            info.last = entry
            return ...
        end
        if not entry then
            local graph = capture_graph(callable, inputs)
            graph.regions = fusion(graph)
            entry = { graph = graph, user_count = module and count or arity }
            local descriptors = {}
            for index = 1, arity do
                local input = inputs[index]
                local state = tensor.state(input)
                if state then
                    descriptors[index] = { kind = "tensor", device = state.buffer.device, dtype = state.buffer.dtype,
                        shape = layout.copy(state.shape), strides = layout.copy(state.strides), alias = aliases[input] }
                else
                    descriptors[index] = { kind = "key", alias = aliases[input] }
                end
            end
            entry.inputs = descriptors
            if module then
                entry.state_tensors = {}
                for index = count + 1, arity do entry.state_tensors[#entry.state_tensors + 1] = inputs[index] end
            end
        end
        return completed(replay(entry.graph, inputs))
    end
    registry[compiled] = info
    return compiled
end
