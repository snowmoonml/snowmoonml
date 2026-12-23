-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local device = require("snowmoon.core.device")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")
local tape = require("snowmoon.autograd.tape")

local methods = {}
local forward_modes = setmetatable({}, { __mode = "k" })
local jit_scopes = setmetatable({}, { __mode = "k" })
local shard_scopes = setmetatable({}, { __mode = "k" })
local shard_slots = setmetatable({}, { __mode = "k" })
local main_thread = {}
local function jit_scope() return jit_scopes[coroutine.running() or main_thread] end

local function bound(value)
    if shard_slots[value] then
        local bindings = shard_scopes[coroutine.running() or main_thread]
        assert(bindings and bindings[value], "sharded parameters are available inside a sharded model call")
        return bindings[value]
    end
    local scope = jit_scope()
    return scope and scope.tensors[value] or value
end

local metatable = {
    __index = function(self, name)
        if type(name) == "number" then name = tostring(name) end
        return bound(self._members[name]) or methods[name]
    end,
    __newindex = function(self, name, value)
        assert(self._members[name] == nil, "cannot replace registered module member: " .. tostring(name))
        rawset(self, name, value)
    end,
    __call = function(self, ...)
        local scope = jit_scope()
        assert(not scope or scope.modules[self], "register child modules before calling them inside sm.jit")
        return self:forward(...)
    end,
}
local function is_module(value) return getmetatable(value) == metatable end

local function copy_list(list, valid, label)
    if list == nil then
        return {}
    end
    assert(type(list) == "table", label .. " must be an array")
    local length, count, result = #list, 0, {}
    for index, value in next, list do
        assert(type(index) == "number" and index >= 1 and index <= length and index % 1 == 0,
            label .. " must be a dense array")
        assert(valid(value), "invalid entry in " .. label)
        result[index], count = { name = "_" .. label .. "." .. index, value = value, positional = true }, count + 1
    end
    assert(count == length, label .. " must be a dense array")
    return result
end

local function collect(module, list, visit, seen_modules, seen_tensors, prefix)
    if seen_modules[module] then return end
    seen_modules[module] = true
    for _, entry in ipairs(module[list]) do
        if not seen_tensors or not seen_tensors[entry.value] then
            if seen_tensors then seen_tensors[entry.value] = true end
            visit(entry, prefix and (prefix .. entry.name))
        end
    end
    for _, entry in ipairs(module._children) do
        collect(entry.value, list, visit, seen_modules, seen_tensors, prefix and (prefix .. entry.name .. "."))
    end
end

function methods:parameters()
    local result = {}
    collect(self, "_parameters", function(entry) result[#result + 1] = bound(entry.value) end, {}, {})
    return result
end

function methods:zero_grad()
    capture.require_eager("clearing gradients")
    replay.reject("clearing gradients")
    for _, parameter in ipairs(self:parameters()) do
        rawset(parameter, "grad", nil)
    end
    return self
end

function methods:apply(fn)
    capture.require_eager("applying a function to modules")
    replay.reject("applying a function to modules")
    assert(type(fn) == "function", "Module:apply expects a function")
    for _, module in self:named_modules() do fn(module) end
    return self
end

function methods:add_module(name, child)
    return self:register_module(name, child)
end

function methods:to(target)
    capture.require_eager("moving module tensors")
    replay.reject("moving module tensors")
    target = device.normalize(target)
    local moved, seen = {}, {}
    local function move(value)
        local state = assert(tensor.state(value))
        if state.buffer.device == target then return value end
        if moved[value] then return moved[value] end
        local result = tape.no_grad(function() return value:to(target) end)
        moved[value] = result
        return result
    end
    local function relocate(module)
        if seen[module] then return end
        seen[module] = true
        for _, list in ipairs({ "_parameters", "_buffers" }) do
            for _, entry in ipairs(module[list]) do
                local updated = move(entry.value)
                if updated ~= entry.value then
                    entry.value = updated
                    if not entry.positional then module._members[entry.name] = updated end
                end
            end
        end
        for _, child in ipairs(module._children) do relocate(child.value) end
    end
    relocate(self)
    return self
end

local function named_members(module, list, seen_tensors)
    local entries = {}
    collect(module, list, function(entry, name)
        entries[#entries + 1] = { name, bound(entry.value), entry.persistent }
    end, {}, seen_tensors, "")
    local index = 0
    return function()
        index = index + 1
        local entry = entries[index]
        if entry then return unpack(entry) end
    end
end

function methods:named_parameters()
    return named_members(self, "_parameters", {})
end

function methods:named_buffers()
    return named_members(self, "_buffers")
end

function methods:named_modules()
    local entries, seen = {}, {}
    local function visit(module, name)
        if seen[module] then return end
        seen[module] = true
        entries[#entries + 1] = { name, module }
        local prefix = name == "" and "" or name .. "."
        for _, child in ipairs(module._children) do visit(child.value, prefix .. child.name) end
    end
    visit(self, "")
    local index = 0
    return function()
        index = index + 1
        local entry = entries[index]
        if entry then return unpack(entry) end
    end
end

local function set_training(module, mode, seen)
    if seen[module] then return end
    seen[module] = true
    module._training = mode
    for _, entry in ipairs(module._children) do
        set_training(entry.value, mode, seen)
    end
end

function methods:train(mode)
    capture.require_eager("changing module training mode")
    replay.reject("changing module training mode")
    if mode == nil then mode = true end
    assert(type(mode) == "boolean", "module training mode must be a boolean")
    set_training(self, mode, {})
    return self
end

function methods:eval()
    return methods.train(self, false)
end

function methods:training_mode()
    local scope = jit_scope()
    if scope then
        assert(scope.modules[self], "register child modules before reading their mode inside sm.jit")
    else
        capture.require_eager("reading module training mode")
    end
    replay.reject("reading module training mode")
    local mode = forward_modes[coroutine.running() or main_thread]
    if mode ~= nil then return mode end
    return self._training
end

local function finish_call(thread, previous, ok, ...)
    forward_modes[thread] = previous
    if not ok then error((...), 0) end
    return ...
end

local function call_mode(options)
    assert(type(options) == "table" and type(rawget(options, "training")) == "boolean",
        "module call expects { training = true } or { training = false }")
    for key in next, options do
        assert(key == "training", "unknown module call option: " .. tostring(key))
    end
    return options.training
end

function methods:call(options, ...)
    local scope = jit_scope()
    if scope then
        assert(scope.modules[self], "register child modules before overriding their mode inside sm.jit")
    else
        capture.require_eager("setting a forward mode")
    end
    replay.reject("setting a forward mode")
    local thread = coroutine.running() or main_thread
    local previous = forward_modes[thread]
    forward_modes[thread] = call_mode(options)
    return finish_call(thread, previous, pcall(self.forward, self, ...))
end

function methods:_jit_state(options)
    assert(is_module(self), "sm.jit expects a function or module")
    local override
    if options ~= nil then override = call_mode(options)
    else override = forward_modes[coroutine.running() or main_thread] end

    local modules, tensors, seen, guards, modes = {}, {}, {}, {}, {}
    local function add(value)
        if seen[value] then return end
        seen[value] = true
        tensors[#tensors + 1] = value
    end
    for _, module in self:named_modules() do
        assert(not module._sharded, "sm.jit cannot compile a sharded module")
        modules[module] = true
        guards[#guards + 1] = module
        guards[#guards + 1] = module.forward
        guards[#guards + 1] = module._jit_revision or 0
        local mode = override
        if mode == nil then mode = module._training end
        modes[#modes + 1] = mode == nil and "u" or (mode and "t" or "e")
        for _, entry in ipairs(module._parameters) do add(entry.value) end
        for _, entry in ipairs(module._buffers) do add(entry.value) end
    end
    return tensors, table.concat(modes), guards, function(count, ...)
        local args, bindings = { ... }, {}
        for i, value in ipairs(tensors) do bindings[value] = args[count + i] end
        local thread = coroutine.running() or main_thread
        jit_scopes[thread], forward_modes[thread] = { tensors = bindings, modules = modules }, override
        local function finish(ok, ...)
            jit_scopes[thread], forward_modes[thread] = nil, nil
            if not ok then error((...), 0) end
            return ...
        end
        return finish(pcall(self, unpack(args, 1, count)))
    end
end

function methods:update_buffer(name, value)
    for _, entry in ipairs(self._buffers) do
        if not entry.positional and entry.name == name then
            local scope = jit_scope()
            assert(not capture.current() or (scope and scope.modules[self]),
                "buffer updates inside sm.jit require a compiled module")
            return registry.update_buffer(bound(entry.value), value)
        end
    end
    error("module has no registered buffer named " .. tostring(name), 2)
end

local function state_tensors(module)
    local values, names, storage = {}, {}, {}
    local function add(entry, name)
        local value = bound(entry.value)
        local buffer = tensor.state(value).buffer
        local first = storage[buffer]
        if first then
            assert(values[first] == value, "module state tensors share storage: " .. first .. " and " .. name)
            return
        end
        values[name] = value
        names[#names + 1] = name
        storage[buffer] = name
    end

    collect(module, "_parameters", add, {}, {}, "")
    collect(module, "_buffers", function(entry, name)
        if entry.persistent then add(entry, name) end
    end, {}, nil, "")
    return values, names, storage
end

function methods:_checkpoint_state_dict()
    local values = state_tensors(self)
    return values
end

function methods:state_view()
    capture.require_eager("exporting a module state view")
    local values, names = state_tensors(self)
    for _, name in ipairs(names) do values[name] = values[name]:detach() end
    return values
end

function methods:state_dict()
    capture.require_eager("exporting a module state snapshot")
    local values, names = state_tensors(self)
    return tape.no_grad(function()
        for _, name in ipairs(names) do values[name] = values[name]:clone() end
        return values
    end)
end

function methods:prepare_load_state_dict(saved)
    capture.require_eager("loading module state")
    replay.reject("loading module state")
    assert(type(saved) == "table" and not getmetatable(saved), "expected a plain module state table")
    local targets, names, storage = state_tensors(self)
    local failures = {}
    for name in pairs(saved) do
        if targets[name] == nil then failures[#failures + 1] = "unexpected " .. tostring(name) end
    end
    for _, name in ipairs(names) do
        local target, value = targets[name], saved[name]
        local destination, source = tensor.state(target), tensor.state(value)
        if value == nil then
            failures[#failures + 1] = "missing " .. name
        elseif not source then
            failures[#failures + 1] = name .. ": expected a tensor"
        else
            if not layout.same_shape(source.shape, destination.shape) then
                failures[#failures + 1] = ("%s: shape mismatch (expected {%s}, got {%s})")
                    :format(name, table.concat(destination.shape, ", "), table.concat(source.shape, ", "))
            end
            if source.buffer.dtype ~= destination.buffer.dtype then
                failures[#failures + 1] = ("%s: dtype mismatch (expected %s, got %s)")
                    :format(name, destination.buffer.dtype, source.buffer.dtype)
            end
            local ok, reason = pcall(function()
                tensor.assert_writable(destination)
                tape.assert_writes_allowed(target)
            end)
            if not ok then failures[#failures + 1] = name .. ": " .. tostring(reason) end
        end
    end
    if #failures > 0 then
        table.sort(failures)
        error("module state is incompatible:\n" .. table.concat(failures, "\n"), 2)
    end

    for path, module in self:named_modules() do
        local validate = rawget(module, "_validate_state")
        if validate then validate(saved, path == "" and "" or path .. ".") end
    end

    local sources = tape.no_grad(function()
        local prepared = {}
        for _, name in ipairs(names) do
            local value = saved[name]
            local input, target = tensor.state(value), tensor.state(targets[name])
            -- A live state view can refer to a target that will be overwritten earlier in this load.
            if storage[input.buffer] or not layout.is_contiguous(input)
                or (input.buffer.device ~= target.buffer.device and not layout.is_contiguous(target)) then
                value = value:to(target.buffer.device)
            end
            prepared[name] = value
        end
        return prepared
    end)
    return function()
        tape.no_grad(function()
            for _, name in ipairs(names) do targets[name]:copy_(sources[name]) end
        end)
    end
end

function methods:load_state_dict(saved)
    self:prepare_load_state_dict(saved)()
    return self
end

local function contains(module, target, seen)
    if module == target then return true end
    if seen[module] then return false end
    seen[module] = true
    for _, entry in ipairs(module._children) do
        if contains(entry.value, target, seen) then return true end
    end
    return false
end

local function register(self, entries, name, value, persistent)
    capture.require_eager("registering module members")
    assert(not self._sharded, "cannot add members to a sharded module")
    assert(type(name) == "string" and name ~= "" and not name:find(".", 1, true),
        "module member name must be a nonempty string without dots")
    local existing = rawget(self, name)
    assert(not self._members[name] and not methods[name] and name ~= "forward"
        and name ~= "_members" and name ~= "_parameters" and name ~= "_buffers" and name ~= "_children"
        and name ~= "_training" and name ~= "_jit_revision" and name ~= "_sharded"
        and (existing == nil or existing == value),
        "module member name is already in use: " .. name)
    rawset(self, name, nil)
    self._members[name] = value
    self._jit_revision = (self._jit_revision or 0) + 1
    for _, entry in ipairs(entries) do
        if entry.positional and entry.value == value then
            entry.name, entry.positional = name, nil
            return self
        end
    end
    entries[#entries + 1] = { name = name, value = value, persistent = persistent }
    return self
end

function methods:register_parameter(name, parameter)
    assert(tensor.state(parameter), "register_parameter expects a tensor")
    return register(self, self._parameters, name, parameter)
end

function methods:register_buffer(name, buffer, options)
    assert(tensor.state(buffer), "register_buffer expects a tensor")
    local persistent = true
    if options ~= nil then
        assert(type(options) == "table", "buffer options must be a table")
        for key in next, options do
            assert(key == "persistent", "unknown buffer option: " .. tostring(key))
        end
        local value = rawget(options, "persistent")
        assert(value == nil or type(value) == "boolean", "buffer persistent must be a boolean")
        persistent = value ~= false
    end
    return register(self, self._buffers, name, buffer, persistent)
end

function methods:register_module(name, child)
    assert(is_module(child), "register_module expects a module")
    assert(not contains(child, self, {}), "register_module would create a module cycle")
    return register(self, self._children, name, child)
end

-- Prepare a topology change without modifying the model until its shard
-- allocations and the distributed schema check have both succeeded.
function methods:_prepare_parameter_shards()
    local modules, slots = {}, {}
    for _, module in self:named_modules() do
        assert(not module._sharded, "model already has sharded parameters")
        modules[#modules + 1] = module
        for _, entry in ipairs(module._parameters) do
            assert(not entry.positional, "sharded parameters must be registered by name")
            slots[entry.value] = slots[entry.value] or {}
        end
    end
    return slots, function()
        for _, module in ipairs(modules) do
            module._sharded = true
            for _, entry in ipairs(module._parameters) do
                local slot = slots[entry.value]
                shard_slots[slot] = true
                entry.value, module._members[entry.name] = slot, slot
            end
        end
    end
end

function methods:_with_parameter_shards(bindings, fn, ...)
    local thread = coroutine.running() or main_thread
    assert(not shard_scopes[thread], "cannot nest sharded model calls")
    shard_scopes[thread] = bindings
    local function finish(ok, ...)
        shard_scopes[thread] = nil
        if not ok then error((...), 0) end
        return ...
    end
    return finish(pcall(fn, self, ...))
end

return function(forward, parameters, children)
    assert(type(forward) == "function", "Module expects a forward function")
    return setmetatable({
        forward = forward,
        _members = {},
        _parameters = copy_list(parameters, tensor.state, "parameters"),
        _buffers = {},
        _children = copy_list(children, is_module, "children"),
    }, metatable)
end
