-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local forward = require("snowmoon.autograd.forward")
local replay = require("snowmoon.core.replay")
local storage = require("snowmoon.core.storage")
local tensor = require("snowmoon.core.tensor")

local tape = {}
local main_thread = {}
local scopes = setmetatable({}, { __mode = "k" })
local attachment, leaf, consumed = {}, {}, {}
local default = { graph = {}, recording = true }

local function current()
    return scopes[coroutine.running() or main_thread] or default
end

local function pack(...)
    return { count = select("#", ...), ... }
end

local function with_scope(graph, recording, protection, parent, fn, ...)
    capture.require_eager("changing the autograd scope")
    local thread = coroutine.running() or main_thread
    local previous = scopes[thread]
    scopes[thread] = { graph = graph, recording = recording, protection = protection, parent = parent }
    local result = pack(pcall(fn, ...))
    scopes[thread] = previous
    if not result[1] then
        error(result[2], 0)
    end
    return unpack(result, 2, result.count)
end

function tape.scope(graph, recording, fn, ...)
    return with_scope(graph, recording, current().protection, nil, fn, ...)
end

function tape.custom_callback(buffers, fn, ...)
    return with_scope({}, false, { buffers = buffers, parent = current().protection }, nil, fn, ...)
end

-- Preserve the active graph/recording mode while protecting callback buffers.
-- Used by custom forward-mode rules whose operations may need outer reverse tracing.
function tape.protected_callback(buffers, fn, ...)
    local scope = current()
    return with_scope(scope.graph, scope.recording,
        { buffers = buffers, parent = scope.protection }, scope.parent, fn, ...)
end

function tape.functional_scope(graph, fn, ...)
    local outer = current()
    local parent = outer.recording and outer.graph.functional and outer or nil
    return with_scope(graph, true, outer.protection, parent, fn, ...)
end

function tape.functional_backward(fn, ...)
    local inner = current()
    local outer = inner.parent
    if outer then
        return with_scope(outer.graph, true, inner.protection, outer.parent, fn, true, ...)
    end
    return tape.scope(inner.graph, false, fn, false, ...)
end

function tape.graph()
    return current().graph
end

function tape.recording()
    return current().recording
end

function tape.higher_order()
    return current().parent ~= nil
end

local function entry(graph, value)
    local entries = type(value) == "table" and rawget(value, attachment)
    return entries and entries[graph] or nil
end

local function attach(graph, value, state)
    local entries = rawget(value, attachment)
    if not entries then
        entries = setmetatable({}, { __mode = "k" })
        rawset(value, attachment, entries)
    end
    entries[graph] = state
end

function tape.single_use(inputs, fn, ...)
    local scope = current()
    local graph = { single_use = true }
    for _, input in ipairs(inputs) do
        local tracked = entry(scope.graph, input)
        assert(tracked == nil or tracked == leaf, "single-use graph inputs must be leaves")
        if tracked then attach(graph, input, leaf) end
    end
    return tape.scope(graph, scope.recording, fn, ...)
end

function tape.node(graph, value)
    local tracked = entry(graph, value)
    if tracked ~= leaf then
        return tracked
    end
end

function tape.backward_node(graph, value)
    local node = tape.node(graph, value)
    assert(node ~= consumed,
        "backward graph was already consumed; use retain_graph = true on the earlier backward call or rerun forward")
    return node
end

function tape.discard_node(graph, value)
    rawget(value, attachment)[graph] = consumed
end

function tape.is_leaf(graph, value)
    return entry(graph, value) == leaf
end

function tape.requires_grad(value)
    capture.require_eager("reading autograd state")
    return entry(tape.graph(), value) ~= nil
end

function tape.tracks(value)
    local scope = current()
    while scope and scope.recording do
        if entry(scope.graph, value) then return true end
        scope = scope.parent
    end
    return false
end

function tape.tracked_in(graph, value)
    return entry(graph, value) ~= nil
end

function tape.require_grad(value, enabled)
    capture.require_eager("changing autograd state")
    replay.reject("changing tensor gradient state")
    local graph = tape.graph()
    local state = assert(tensor.state(value), "requires_grad_ expects a tensor")
    assert(tape.node(graph, value) == nil, "requires_grad_ only supports leaf tensors")
    assert(type(enabled) == "boolean", "requires_grad must be a boolean")
    assert(not enabled or not dtype.is_integer(state.buffer.dtype),
        "integer tensors cannot require gradients")
    assert(not enabled or state.buffer.dtype ~= "bool", "boolean tensors cannot require gradients")
    attach(graph, value, enabled and leaf or nil)
    return value
end

function tape.no_grad(fn, ...)
    assert(type(fn) == "function", "no_grad expects a function")
    return tape.scope(tape.graph(), false, fn, ...)
end

local function assert_writes_allowed(protection, value)
    local state = tensor.state(value)
    while protection and state do
        assert(not protection.buffers[state.buffer], "custom_gradient cannot modify its inputs or saved tensors")
        protection = protection.parent
    end
end

function tape.assert_writes_allowed(value)
    local protection = current().protection
    if protection then assert_writes_allowed(protection, value) end
end

function tape.before_write(count, ...)
    assert(not forward.active(), "in-place tensor writes are unavailable inside jvp")
    replay.reject("in-place tensor writes")
    local scope = current()
    if scope.protection then assert_writes_allowed(scope.protection, (...)) end
    if not scope.recording then
        return
    end
    for index = 1, count do
        assert(not tape.tracks((select(index, ...))), "tracked in-place writes require no_grad")
    end
end

function tape.verify_version(name, label, value, expected)
    local actual = storage.version(tensor.state(value).buffer)
    if actual ~= expected then
        error(("%s saved %s was modified in place (expected version %s, got %s)")
            :format(name, label, expected, actual), 0)
    end
end

local function record(graph, definition, arity, result, plan, ...)
    local parents
    for index = 1, arity do
        local value = select(index, ...)
        if index ~= definition.mask_argument and entry(graph, value) then
            parents = parents or {}
            parents[index] = value
        end
    end
    if not parents then
        return
    end

    local arguments, saved = {}, {}
    for index = 1, arity do
        arguments[index] = select(index, ...)
    end
    local save = definition.save_inputs
    if type(save) == "function" then
        save = save(parents)
    end
    for _, index in ipairs(save or {}) do
        local state = tensor.state(arguments[index])
        if state then
            saved[index] = storage.version(state.buffer)
        end
    end
    local save_output = definition.save_output
    if type(save_output) == "function" then
        save_output = save_output(parents)
    end

    -- Each result owns its node, so dropping a result releases its unused predecessors together.
    attach(graph, result, {
        definition = definition, arity = arity, plan = plan, parents = parents, arguments = arguments, saved = saved,
        output_version = save_output and storage.version(tensor.state(result).buffer) or nil,
    })
end

function tape.record(definition, arity, result, plan, ...)
    if plan.stop_gradient then return end
    local scope = current()
    while scope and scope.recording do
        record(scope.graph, definition, arity, result, plan, ...)
        scope = scope.parent
    end
end

local alias = { name = "functional input", higher_order = true, backward = function(gradient) return gradient end }

function tape.forward_input(value, state)
    local root = tensor.alias(state, state.shape, state.strides, state.offset, state.count)
    tape.record(alias, 1, root, {}, value)
    return root
end

function tape.functional_input(input, root)
    -- The inner graph treats each argument as independent. Outer graphs retain its origin.
    local parent = current().parent
    while parent do
        record(parent.graph, alias, 1, root, {}, input)
        parent = parent.parent
    end
    forward.alias(input, root)
    return tape.require_grad(root, true)
end

return tape
