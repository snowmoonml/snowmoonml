-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local device = require("snowmoon.core.device")
local dtype = require("snowmoon.core.dtype")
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

local function collect(module, list, visit, result, seen_modules, seen_tensors, prefix)
    if seen_modules[module] then return end
    seen_modules[module] = true
    for _, entry in ipairs(module[list]) do
        if not seen_tensors or not seen_tensors[entry.value] then
            if seen_tensors then seen_tensors[entry.value] = true end
            visit(result, entry, prefix and (prefix .. entry.name))
        end
    end
    for _, entry in ipairs(module._children) do
        collect(entry.value, list, visit, result, seen_modules, seen_tensors, prefix and (prefix .. entry.name .. "."))
    end
end

-- A traced traversal can keep its visitor alive. Pass the result explicitly
-- so the visitor has no per-model tensors in its upvalues.
local function append_parameter(result, entry)
    result[#result + 1] = bound(entry.value)
end

function methods:parameters()
    local result = {}
    collect(self, "_parameters", append_parameter, result, {}, {})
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

function methods:cpu()
    return self:to("cpu")
end

function methods:cuda()
    return self:to("cuda")
end

function methods:float() return self:to("float32") end
function methods:double() return self:to("float64") end
function methods:bfloat16() return self:to("bfloat16") end
function methods:half() return self:to("float16") end

local function normalize_dtype(value)
    assert(type(value) == "string", "Module:to dtype must be a floating-point dtype")
    local ok, resolved = pcall(dtype.resolve, value)
    assert(ok and dtype.is_floating(resolved.name), "Module:to dtype must be a floating-point dtype")
    return resolved.name
end

function methods:to(target, format)
    capture.require_eager("moving module tensors")
    replay.reject("moving module tensors")
    local target_device, target_dtype
    if type(target) == "table" then
        assert(format == nil, "Module:to accepts either a target table or a device and dtype")
        for key in pairs(target) do
            assert(key == "device" or key == "dtype", "unknown Module:to option: " .. tostring(key))
        end
        assert(target.device ~= nil or target.dtype ~= nil, "Module:to requires a device or dtype")
        if target.device ~= nil then target_device = device.normalize(target.device) end
        if target.dtype ~= nil then target_dtype = normalize_dtype(target.dtype) end
    elseif target == nil or type(target) == "string" then
        if type(target) == "string" then
            local ok, resolved = pcall(dtype.resolve, target)
            if ok and dtype.is_floating(resolved.name) then
                assert(format == nil, "Module:to dtype does not accept a second dtype argument")
                target_dtype = resolved.name
            else
                target_device = target == nil and nil or device.normalize(target)
            end
        else
            target_device = nil
        end
        if format ~= nil then
            assert(target_dtype == nil, "Module:to dtype does not accept a second dtype argument")
            target_dtype = normalize_dtype(format)
        end
        assert(target_device ~= nil or target_dtype ~= nil, "Module:to requires a device or dtype")
    else
        error("expected device 'cpu', 'cuda', 'metal', or 'rocm'", 0)
    end
    local moved, seen = {}, {}
    local function move(value)
        local state = assert(tensor.state(value))
        local need_device = target_device ~= nil and state.buffer.device ~= target_device
        local need_cast = target_dtype ~= nil and dtype.is_floating(state.buffer.dtype)
            and state.buffer.dtype ~= target_dtype
        if not need_device and not need_cast then return value end
        if moved[value] then return moved[value] end
        local tracked = tape.requires_grad(value)
        local result = tape.no_grad(function()
            local current = value
            if need_device then current = current:to(target_device) end
            if need_cast then
                local next_state = tensor.state(current)
                if dtype.is_floating(next_state.buffer.dtype) and next_state.buffer.dtype ~= target_dtype then
                    current = current:cast(target_dtype)
                end
            end
            return current
        end)
        if tracked and not tape.requires_grad(result) then tape.require_grad(result, true) end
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

local function append_named_member(result, entry, name)
    result[#result + 1] = { name, bound(entry.value), entry.persistent }
end

local function named_members(module, list, seen_tensors)
    local entries = {}
    collect(module, list, append_named_member, entries, {}, seen_tensors, "")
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

function methods:named_children()
    local entries, seen = {}, {}
    for _, entry in ipairs(self._children) do
        local child = entry.value
        if not seen[child] then
            seen[child] = true
            entries[#entries + 1] = { entry.name, child }
        end
    end
    local index = 0
    return function()
        index = index + 1
        local entry = entries[index]
        if entry then return entry[1], entry[2] end
    end
end

function methods:children()
    local iterator = self:named_children()
    return function()
        local _, child = iterator()
        return child
    end
end

function methods:modules()
    local iterator = self:named_modules()
    return function()
        local _, module = iterator()
        return module
    end
end

function methods:freeze()
    return self:requires_grad_(false)
end

function methods:unfreeze()
    return self:requires_grad_(true)
end

function methods:is_training()
    return self:training_mode() == true
end

function methods:get_parameter(name)
    assert(type(name) == "string" and name ~= "", "Module:get_parameter expects a nonempty string name")
    for parameter_name, parameter in self:named_parameters() do
        if parameter_name == name then return parameter end
    end
    return nil
end

function methods:get_buffer(name)
    assert(type(name) == "string" and name ~= "", "Module:get_buffer expects a nonempty string name")
    for buffer_name, buffer in self:named_buffers() do
        if buffer_name == name then return buffer end
    end
    return nil
end

function methods:buffers()
    local result, seen = {}, {}
    for _, parameter in self:named_buffers() do
        if not seen[parameter] then
            seen[parameter] = true
            result[#result + 1] = parameter
        end
    end
    return result
end

function methods:num_buffers()
    local count = 0
    for _ in ipairs(self:buffers()) do count = count + 1 end
    return count
end

function methods:num_modules()
    local count = 0
    for _ in self:named_modules() do count = count + 1 end
    return count
end

function methods:has_submodule(name)
    assert(type(name) == "string", "Module:has_submodule expects a string name")
    if name == "" then return true end
    for module_name in self:named_modules() do
        if module_name == name then return true end
    end
    return false
end

function methods:has_module(name)
    return self:has_submodule(name)
end

function methods:num_children()
    local count = 0
    for _ in self:named_children() do count = count + 1 end
    return count
end

function methods:named_trainable_parameters()
    local entries = {}
    for _, parameter in ipairs(self:parameters()) do
        -- Collected below with names from named_parameters to preserve deduplication.
        local _ = parameter
    end
    local seen = {}
    local iterator = self:named_parameters()
    while true do
        local name, parameter = iterator()
        if name == nil then break end
        if not seen[parameter] and parameter:requires_grad() then
            seen[parameter] = true
            entries[#entries + 1] = { name, parameter }
        end
    end
    local index = 0
    return function()
        index = index + 1
        local entry = entries[index]
        if entry then return entry[1], entry[2] end
    end
end

function methods:num_trainable_parameters()
    return self:num_parameters(true)
end

function methods:num_parameters(only_trainable)
    if only_trainable == nil then only_trainable = false end
    assert(type(only_trainable) == "boolean", "Module:num_parameters expects a boolean flag")
    local seen, count = {}, 0
    for _, parameter in ipairs(self:parameters()) do
        if not seen[parameter] then
            seen[parameter] = true
            if not only_trainable or parameter:requires_grad() then
                count = count + tensor.state(parameter).count
            end
        end
    end
    return count
end

function methods:trainable_parameters()
    local seen, result = {}, {}
    for _, parameter in ipairs(self:parameters()) do
        if not seen[parameter] then
            seen[parameter] = true
            if parameter:requires_grad() then result[#result + 1] = parameter end
        end
    end
    return result
end

local function remove_member(self, entries, name, label)
    capture.require_eager(label)
    replay.reject(label)
    assert(type(name) == "string" and name ~= "" and not name:find(".", 1, true),
        label .. " expects a nonempty module member name without dots")
    for index, entry in ipairs(entries) do
        if entry.name == name then
            table.remove(entries, index)
            self._members[name] = nil
            rawset(self, name, nil)
            self._jit_revision = (self._jit_revision or 0) + 1
            return entry.value
        end
    end
    return nil
end

function methods:remove_parameter(name)
    return remove_member(self, self._parameters, name, "remove_parameter")
end

function methods:remove_buffer(name)
    return remove_member(self, self._buffers, name, "remove_buffer")
end

function methods:remove_module(name)
    return remove_member(self, self._children, name, "remove_module")
end

function methods:has_parameter(name)
    return self:get_parameter(name) ~= nil
end

function methods:has_buffer(name)
    return self:get_buffer(name) ~= nil
end

function methods:get_submodule(name)
    assert(type(name) == "string", "Module:get_submodule expects a string name")
    if name == "" then return self end
    for module_name, module in self:named_modules() do
        if module_name == name then return module end
    end
    error("Module has no submodule " .. name, 2)
end

function methods:requires_grad_(flag)
    capture.require_eager("changing parameter gradient tracking")
    replay.reject("changing parameter gradient tracking")
    if flag == nil then flag = true end
    assert(type(flag) == "boolean", "Module:requires_grad_ expects a boolean flag")
    local seen = {}
    for _, parameter in ipairs(self:parameters()) do
        if not seen[parameter] then
            seen[parameter] = true
            parameter:requires_grad_(flag)
        end
    end
    return self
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
        local record, transform = capture.current()
        if not (record and (transform == "ONNX export" or transform == "sm.vmap")) then
            capture.require_eager("reading module training mode")
        end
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

local function add_state(result, entry, name)
    local value = bound(entry.value)
    local buffer = tensor.state(value).buffer
    local first = result.storage[buffer]
    if first then
        assert(result.values[first] == value, "module state tensors share storage: " .. first .. " and " .. name)
        return
    end
    result.values[name] = value
    result.names[#result.names + 1] = name
    result.storage[buffer] = name
end

local function add_persistent_state(result, entry, name)
    if entry.persistent then add_state(result, entry, name) end
end

local function state_tensors(module)
    local result = { values = {}, names = {}, storage = {} }
    collect(module, "_parameters", add_state, result, {}, {}, "")
    collect(module, "_buffers", add_persistent_state, result, {}, nil, "")
    return result.values, result.names, result.storage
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
