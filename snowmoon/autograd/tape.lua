local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local replay = require("snowmoon.core.replay")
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

local function with_scope(graph, recording, protection, fn, ...)
    capture.require_eager("changing the autograd scope")
    local thread = coroutine.running() or main_thread
    local previous = scopes[thread]
    scopes[thread] = { graph = graph, recording = recording, protection = protection }
    local result = pack(pcall(fn, ...))
    scopes[thread] = previous
    if not result[1] then
        error(result[2], 0)
    end
    return unpack(result, 2, result.count)
end

function tape.scope(graph, recording, fn, ...)
    return with_scope(graph, recording, current().protection, fn, ...)
end

function tape.custom_callback(buffers, fn, ...)
    return with_scope({}, false, { buffers = buffers, parent = current().protection }, fn, ...)
end

function tape.graph()
    return current().graph
end

function tape.recording()
    return current().recording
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
    replay.reject("in-place tensor writes")
    local scope = current()
    if scope.protection then assert_writes_allowed(scope.protection, (...)) end
    if not scope.recording then
        return
    end
    for index = 1, count do
        assert(entry(scope.graph, (select(index, ...))) == nil, "tracked in-place writes require no_grad")
    end
end

function tape.verify_version(name, label, value, expected)
    local actual = tensor.state(value).buffer.version
    if actual ~= expected then
        error(("%s saved %s was modified in place (expected version %s, got %s)")
            :format(name, label, expected, actual), 0)
    end
end

function tape.record(definition, arity, result, plan, ...)
    local scope = current()
    if not scope.recording or plan.stop_gradient then
        return
    end

    local graph = scope.graph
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
            saved[index] = state.buffer.version
        end
    end
    local save_output = definition.save_output
    if type(save_output) == "function" then
        save_output = save_output(parents)
    end

    -- Each result owns its node, so dropping a result releases its unused predecessors together.
    attach(graph, result, {
        definition = definition, arity = arity, plan = plan, parents = parents, arguments = arguments, saved = saved,
        output_version = save_output and tensor.state(result).buffer.version or nil,
    })
end

return tape
