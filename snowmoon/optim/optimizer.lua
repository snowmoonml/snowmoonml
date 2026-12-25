-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local optimizer = {}
local methods = {}

local function validate_option(defaults, name, value)
    assert(defaults[name] ~= nil, "unknown optimizer option: " .. tostring(name))
    if type(defaults[name]) == "boolean" then
        assert(type(value) == "boolean", name .. " must be a boolean")
        return
    end
    assert(type(value) == "number" and value >= 0 and value < math.huge,
        name .. " must be a finite non-negative number")
end

function optimizer.options(defaults, options)
    if options == nil then
        options = {}
    end
    assert(type(options) == "table", "optimizer options must be a table")
    local settings = {}
    for name, value in pairs(defaults) do
        settings[name] = value
    end
    for name, value in pairs(options) do
        validate_option(defaults, name, value)
        settings[name] = value
    end
    return settings
end

local function array_size(values, label)
    assert(type(values) == "table", label)
    local count, length = 0, #values
    for index in next, values do
        assert(type(index) == "number" and index >= 1 and index <= length and index % 1 == 0, label)
        count = count + 1
    end
    assert(count == length, label)
    return length
end

function optimizer.new(parameters, kind, settings, update, try_fused, validate, state_fields, codec)
    array_size(parameters, "optimizer expects a dense parameter array")
    local grouped = type(parameters[1]) == "table" and not tensor.state(parameters[1])
    local specifications = grouped and parameters or { { params = parameters } }
    local unique, groups, seen, storage = {}, {}, {}, {}
    local graph = tape.graph()
    local function parse(base, overrides)
        if codec then return codec.parse(base, overrides) end
        return optimizer.options(base, overrides)
    end
    if validate then validate(settings) end
    for index, spec in ipairs(specifications) do
        assert(type(spec) == "table" and type(rawget(spec, "params")) == "table",
            "optimizer groups require a params array")
        if grouped then array_size(spec.params, "optimizer expects a dense parameter array") end
        local overrides = {}
        for key, value in next, spec do
            if key ~= "params" then overrides[key] = value end
        end
        local options = grouped and parse(settings, overrides) or settings
        if grouped and validate then validate(options) end
        local group = { parameters = {}, settings = options, uses_default_lr = overrides.lr == nil }
        groups[index] = group
        for _, value in ipairs(spec.params) do
            local state = tensor.state(value)
            assert(state and not tape.node(graph, value), "optimizer parameters must be leaf tensors")
            assert(state.buffer.dtype == "float32" or state.buffer.dtype == "float64",
                "optimizer parameters must be float32 or float64")
            if grouped then
                assert(not seen[value], "optimizer parameter appears more than once")
                local owner = storage[state.buffer]
                assert(not owner or owner == index, "optimizer parameter groups share storage")
                storage[state.buffer] = index
            end
            if not seen[value] then
                seen[value] = true
                group.parameters[#group.parameters + 1] = value
                unique[#unique + 1] = value
            end
        end
    end
    return setmetatable({ _parameters = unique, _kind = kind, _settings = settings, _state = {},
        _groups = groups, _grouped = grouped, _update = update, _try_fused = try_fused,
        _state_fields = state_fields, _codec = codec, _seen = seen, _storage = storage,
        _validate = validate,
        _step_pre_hooks = {}, _step_post_hooks = {},
        _state_dict_pre_hooks = {}, _state_dict_post_hooks = {},
        _load_state_dict_pre_hooks = {}, _load_state_dict_post_hooks = {},
        _next_hook_id = 1 }, { __index = methods })
end

local function copy_moment(value, parameter)
    local source, target = tensor.state(value), tensor.state(parameter)
    assert(source and source.buffer.dtype == target.buffer.dtype and layout.same_shape(source.shape, target.shape),
        "optimizer moment must match its parameter shape and dtype")
    return value:to(target.buffer.device)
end

local function copy_state(state, parameter, fields)
    assert(fields and type(state) == "table" and type(state.step) == "number"
        and state.step >= 1 and state.step < 2^53 and state.step % 1 == 0, "invalid optimizer state")
    local result = { step = state.step }
    for name in pairs(state) do
        assert(name == "step" or fields[name], "unexpected optimizer state field: " .. tostring(name))
    end
    for name, kind in pairs(fields) do
        if kind == "scalar" then
            local value = state[name]
            assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
                "optimizer scalar state must be finite")
            result[name] = value
        elseif type(kind) == "function" then
            local expected = kind(parameter)
            local source, target = tensor.state(state[name]), tensor.state(parameter)
            assert(source and source.buffer.dtype == target.buffer.dtype
                and layout.same_shape(source.shape, expected),
                "optimizer moment must match its parameter shape and dtype")
            result[name] = state[name]:to(target.buffer.device)
        elseif type(kind) == "table" and kind.tensors then
            local values = state[name]
            local shapes = kind.shapes
            assert(type(values) == "table" and getmetatable(values) == nil,
                "optimizer moment list must be a plain array")
            local count, length = 0, #shapes
            for key in pairs(values) do
                assert(type(key) == "number" and key >= 1 and key <= length and key % 1 == 0,
                    "optimizer moment list must be a dense array")
                count = count + 1
            end
            assert(count == length and #values == length, "optimizer moment list length mismatch")
            local target = tensor.state(parameter)
            local copies = {}
            for index = 1, length do
                local source = tensor.state(values[index])
                assert(source and source.buffer.dtype == target.buffer.dtype
                    and layout.same_shape(source.shape, shapes[index]),
                    "optimizer moment must match its parameter shape and dtype")
                copies[index] = values[index]:to(target.buffer.device)
            end
            result[name] = copies
        else
            assert(kind == true, "invalid optimizer state field descriptor")
            result[name] = copy_moment(state[name], parameter)
        end
    end
    return result
end

local function each_parameter(self, names, visit)
    local index = 0
    for _, group in ipairs(self._groups) do
        for _, parameter in ipairs(group.parameters) do
            index = index + 1
            local fields = self._state_fields and self._state_fields(group.settings, parameter) or nil
            visit(parameter, names and names[parameter] or index, fields)
        end
    end
end

local function register_hook(self, field, hook, label)
    assert(type(hook) == "function", label .. " hook must be a function")
    capture.require_eager("registering an optimizer hook")
    replay.reject("registering an optimizer hook")
    local id = self._next_hook_id
    self._next_hook_id = id + 1
    local entry = { hook = hook, active = true }
    self[field][id] = entry
    return {
        id = id,
        remove = function(handle)
            entry.active = false
            self[field][id] = nil
            return handle
        end,
    }
end

function methods:register_step_pre_hook(hook)
    return register_hook(self, "_step_pre_hooks", hook, "step pre")
end

function methods:register_step_post_hook(hook)
    return register_hook(self, "_step_post_hooks", hook, "step post")
end

function methods:register_state_dict_pre_hook(hook)
    return register_hook(self, "_state_dict_pre_hooks", hook, "state_dict pre")
end

function methods:register_state_dict_post_hook(hook)
    return register_hook(self, "_state_dict_post_hooks", hook, "state_dict post")
end

function methods:register_load_state_dict_pre_hook(hook)
    return register_hook(self, "_load_state_dict_pre_hooks", hook, "load_state_dict pre")
end

function methods:register_load_state_dict_post_hook(hook)
    return register_hook(self, "_load_state_dict_post_hooks", hook, "load_state_dict post")
end

local function run_hooks(hooks, optimizer, context)
    local ids = {}
    for id in pairs(hooks) do ids[#ids + 1] = id end
    table.sort(ids)
    for _, id in ipairs(ids) do
        local entry = hooks[id]
        if entry and entry.active then
            entry.hook(optimizer, context)
        end
    end
end

local function state_dict(self, names, membership)
    return tape.no_grad(function()
        local settings = self._codec and self._codec.copy(self._settings) or optimizer.options(self._settings)
        local result = { kind = self._kind, settings = settings, states = {} }
        each_parameter(self, names, function(parameter, key, fields)
            local state = self._state[parameter]
            result.states[key] = state and copy_state(state, parameter, fields) or false
        end)
        result.parameter_groups = membership
        if self._grouped then
            result.groups = {}
            for index, group in ipairs(self._groups) do
                local group_settings = self._codec and self._codec.copy(group.settings)
                    or optimizer.options(group.settings)
                result.groups[index] = { count = #group.parameters, settings = group_settings,
                    uses_default_lr = group.uses_default_lr }
            end
        end
        run_hooks(self._state_dict_pre_hooks, self, result)
        run_hooks(self._state_dict_post_hooks, self, result)
        return result
    end)
end

function methods:state_dict()
    return state_dict(self)
end

function methods:parameters()
    return layout.copy(self._parameters)
end

local function check_settings(expected, actual, label)
    assert(type(actual) == "table", "missing " .. label .. " settings")
    for name, value in pairs(expected) do
        assert(actual[name] == value, label .. " setting mismatch: " .. name)
    end
    for name in pairs(actual) do assert(expected[name] ~= nil, "unknown " .. label .. " setting: " .. tostring(name)) end
end

local function check_membership(data, membership)
    assert(type(data.parameter_groups) == "table" and type(data.states) == "table", "missing named optimizer state")
    local failures = {}
    for name, group in pairs(membership) do
        if data.parameter_groups[name] == nil or data.states[name] == nil then
            failures[#failures + 1] = "missing optimizer parameter " .. name
        elseif data.parameter_groups[name] ~= group then
            failures[#failures + 1] = "optimizer group mismatch for " .. name
        end
    end
    for name in pairs(data.parameter_groups) do
        if not membership[name] then failures[#failures + 1] = "unexpected optimizer parameter " .. tostring(name) end
    end
    for name in pairs(data.states) do
        if not data.parameter_groups[name] then failures[#failures + 1] = "unexpected optimizer state " .. tostring(name) end
    end
    if #failures > 0 then
        table.sort(failures)
        error(table.concat(failures, "\n"), 0)
    end
end

local function prepare_load_state_dict(self, data, names, membership)
    assert(type(data) == "table" and data.kind == self._kind, "optimizer kind mismatch")
    if self._codec then
        self._codec.check(self._settings, data.settings, "optimizer")
    else
        check_settings(self._settings, data.settings, "optimizer")
    end
    if names then
        check_membership(data, membership)
    else
        assert(data.parameter_groups == nil, "named optimizer state requires its model component")
        local mismatch = "optimizer parameter count mismatch"
        assert(array_size(data.states, mismatch) == #self._parameters, mismatch)
    end
    assert(self._grouped == (data.groups ~= nil), "optimizer group layout mismatch")
    if self._grouped then
        local mismatch = "optimizer group count mismatch"
        assert(array_size(data.groups, mismatch) == #self._groups, mismatch)
        for index, group in ipairs(self._groups) do
            local saved, label = data.groups[index], "optimizer group " .. index
            assert(type(saved) == "table" and saved.count == #group.parameters, label .. " parameter count mismatch")
            assert(saved.uses_default_lr == group.uses_default_lr, label .. " learning rate inheritance mismatch")
            if self._codec then
                self._codec.check(group.settings, saved.settings, label)
            else
                check_settings(group.settings, saved.settings, label)
            end
        end
    end
    local states = tape.no_grad(function()
        local result = {}
        each_parameter(self, names, function(parameter, key, fields)
            local state = data.states[key]
            if state ~= false then
                result[parameter] = copy_state(state, parameter, fields)
            end
        end)
        return result
    end)
    return function() self._state = states end
end

function methods:prepare_load_state_dict(data)
    return prepare_load_state_dict(self, data)
end

function methods:_checkpoint_optimizer(names)
    local membership, matched = {}, 0
    for index, group in ipairs(self._groups) do
        for _, parameter in ipairs(group.parameters) do
            local name = names[parameter]
            if name then
                membership[name], matched = index, matched + 1
            end
        end
    end
    if matched == 0 then return self end
    assert(matched == #self._parameters, "checkpoint must include the names of all parameters for this optimizer")
    return {
        state_dict = function() return state_dict(self, names, membership) end,
        prepare_load_state_dict = function(_, data) return prepare_load_state_dict(self, data, names, membership) end,
    }
end

function methods:load_state_dict(data)
    run_hooks(self._load_state_dict_pre_hooks, self, data)
    self:prepare_load_state_dict(data)()
    run_hooks(self._load_state_dict_post_hooks, self, data)
end

function methods:zero_grad()
    capture.require_eager("clearing gradients")
    for _, parameter in ipairs(self._parameters) do
        rawset(parameter, "grad", nil)
    end
end

local function apply_updates(self, active)
    if self._try_fused and self._try_fused(active, self._state) then return end
    for _, entry in ipairs(active) do
        local parameter = entry.parameter
        entry.delta, entry.state = self._update(parameter, entry.gradient, self._state[parameter], entry.settings)
    end
    for _, entry in ipairs(active) do
        entry.parameter:sub_(entry.delta)
        self._state[entry.parameter] = entry.state
    end
end

local function step(self, learning_rate, gradients)
    local override = learning_rate ~= nil and { lr = learning_rate } or nil
    if override then
        if self._codec then
            self._codec.parse(self._settings, override)
        else
            validate_option(self._settings, "lr", learning_rate)
        end
    end
    local active, index = {}, 0
    for _, group in ipairs(self._groups) do
        local settings = group.settings
        if override and group.uses_default_lr then
            settings = self._codec and self._codec.parse(group.settings, override)
                or optimizer.options(group.settings, override)
        end
        for _, parameter in ipairs(group.parameters) do
            index = index + 1
            local grad
            if gradients then
                grad = rawget(gradients, index)
                if grad == false then grad = nil end
            else
                grad = rawget(parameter, "grad")
            end
            if grad ~= nil then
                tape.assert_writes_allowed(parameter)
                local target = tensor.state(parameter)
                local source = assert(tensor.state(grad), "optimizer gradient must be a tensor")
                assert(layout.same_shape(target.shape, source.shape), "optimizer gradient shape must match parameter")
                assert(target.buffer.device == source.buffer.device and target.buffer.dtype == source.buffer.dtype,
                    "optimizer gradient device and dtype must match parameter")
                tensor.assert_writable(target)
                active[#active + 1] = { parameter = parameter, gradient = grad, settings = settings }
            end
        end
    end

    if gradients then
        local written = {}
        for _, entry in ipairs(active) do written[tensor.state(entry.parameter).buffer] = true end
        for _, entry in ipairs(active) do
            assert(not written[tensor.state(entry.gradient).buffer], "explicit gradients must not share updated parameter storage")
        end
    end
    local context = { learning_rate = learning_rate, gradients = gradients, active_count = #active }
    run_hooks(self._step_pre_hooks, self, context)
    tape.no_grad(apply_updates, self, active)
    run_hooks(self._step_post_hooks, self, context)
end

function methods:add_param_group(spec)
    capture.require_eager("adding an optimizer parameter group")
    replay.reject("adding an optimizer parameter group")
    assert(type(spec) == "table" and type(rawget(spec, "params")) == "table",
        "optimizer groups require a params array")
    array_size(spec.params, "optimizer expects a dense parameter array")
    assert(#spec.params > 0, "optimizer param group requires at least one parameter")
    local overrides = {}
    for key, value in next, spec do
        if key ~= "params" then overrides[key] = value end
    end
    local options = self._codec and self._codec.parse(self._settings, overrides)
        or optimizer.options(self._settings, overrides)
    if self._validate then self._validate(options) end
    local index = #self._groups + 1
    local group = { parameters = {}, settings = options, uses_default_lr = overrides.lr == nil }
    local graph = tape.graph()
    for _, value in ipairs(spec.params) do
        local state = tensor.state(value)
        assert(state and not tape.node(graph, value), "optimizer parameters must be leaf tensors")
        assert(state.buffer.dtype == "float32" or state.buffer.dtype == "float64",
            "optimizer parameters must be float32 or float64")
        assert(not self._seen[value], "optimizer parameter appears more than once")
        local owner = self._storage[state.buffer]
        assert(not owner or owner == index, "optimizer parameter groups share storage")
        self._storage[state.buffer] = index
        self._seen[value] = true
        group.parameters[#group.parameters + 1] = value
        self._parameters[#self._parameters + 1] = value
    end
    self._groups[index] = group
    self._grouped = true
    return self
end

function methods:step(learning_rate)
    step(self, learning_rate)
end

function methods:step_with_grads(gradients, learning_rate)
    capture.require_eager("applying explicit gradients")
    replay.reject("applying explicit gradients")
    assert(array_size(gradients, "step_with_grads expects a dense gradient array") == #self._parameters,
        "gradient count must match optimizer parameters")
    step(self, learning_rate, gradients)
end

return optimizer
