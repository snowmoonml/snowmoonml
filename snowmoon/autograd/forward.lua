-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local tensor = require("snowmoon.core.tensor")

local forward = {}
local scopes = setmetatable({}, { __mode = "k" })
local main = {}

local function thread()
    return coroutine.running() or main
end

function forward.active()
    local scope = scopes[thread()]
    return scope ~= nil and not scope.paused
end

function forward.tracks(value)
    local scope = scopes[thread()]
    return scope ~= nil and not scope.paused and scope.tangents[value] ~= nil
end

function forward.alias(source, target)
    local scope = scopes[thread()]
    if scope and not scope.paused then scope.tangents[target] = scope.tangents[source] end
end

local function supports_tangents(name)
    return name == "float32" or name == "float64"
end

local function check_tangent(primal, tangent, name)
    local state = tensor.state(tangent)
    local dtype = primal.buffer.dtype
    assert(state and supports_tangents(dtype) and state.buffer.dtype == dtype,
        name .. " requires a float32 primal and tangent or a float64 primal and tangent")
    assert(state.buffer.device == primal.buffer.device and layout.same_shape(state.shape, primal.shape),
        name .. " requires matching primal and tangent shapes and devices")
end

function forward.record(definition, arity, result, plan, ...)
    if definition.jvp == false or plan.stop_gradient then return end
    local scope = scopes[thread()]
    if not scope or scope.paused then return end
    local tangents
    for i = 1, arity do
        local tangent = scope.tangents[select(i, ...)]
        if tangent then
            tangents = tangents or {}
            tangents[i] = tangent
        end
    end
    if not tangents then return end
    local rule = assert(definition.jvp, "jvp is unavailable for operator " .. definition.name)
    scope.paused = true
    local ok, tangent = pcall(rule, tangents, result, plan, ...)
    scope.paused = false
    if not ok then error(tangent, 0) end
    check_tangent(tensor.state(result), tangent, "jvp for " .. definition.name)
    scope.tangents[result] = tangent
end

local function pack(...)
    return { n = select("#", ...), ... }
end

local function evaluate(scope, alias, fn, primals, tangents, count)
    local inputs = {}
    for i = 1, count do
        local primal = assert(tensor.state(primals[i]), "jvp expects tensor primals")
        local tangent = tangents[i]
        local root = alias(primals[i], primal)
        if tangent ~= false then
            check_tangent(primal, tangent, "jvp input " .. i)
            scope.tangents[root] = tangent
        end
        inputs[i] = root
    end

    local values = pack(fn(unpack(inputs, 1, count)))
    assert(values.n > 0, "jvp expects at least one tensor result")
    local derivatives = {}
    for i = 1, values.n do
        local value = values[i]
        local state = assert(tensor.state(value), "jvp expects tensor results")
        derivatives[i] = scope.tangents[value]
            or (supports_tangents(state.buffer.dtype) and tensor.full_like(value, 0))
    end
    if values.n == 1 then return values[1], derivatives[1] end
    values.n = nil
    return values, derivatives
end

function forward.jvp(alias, fn, primals, tangents)
    capture.require_eager("jvp")
    assert(type(fn) == "function", "jvp expects a function")
    local count = layout.dense_length(primals, "jvp primals", tensor.state)
    assert(count > 0 and layout.dense_length(tangents, "jvp tangents", function(value)
        return value == false or tensor.state(value)
    end) == count,
        "jvp expects a nonempty list of primals and one tangent per primal")
    local key = thread()
    assert(not scopes[key], "nested jvp is unavailable")
    local scope = { tangents = setmetatable({}, { __mode = "k" }) }
    scopes[key] = scope
    local ok, value, tangent = pcall(evaluate, scope, alias, fn, primals, tangents, count)
    scopes[key] = nil
    if not ok then error(value, 0) end
    return value, tangent
end

return forward
