local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local optimizer = {}
local methods = {}

local function validate_option(defaults, name, value)
    assert(defaults[name] ~= nil, "unknown optimizer option: " .. tostring(name))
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

function optimizer.new(parameters, kind, settings, update, try_fused, validate)
    array_size(parameters, "optimizer expects a dense parameter array")
    local grouped = type(parameters[1]) == "table" and not tensor.state(parameters[1])
    local specifications = grouped and parameters or { { params = parameters } }
    local unique, groups, seen, storage = {}, {}, {}, {}
    local graph = tape.graph()
    if validate then validate(settings) end
    for index, spec in ipairs(specifications) do
        assert(type(spec) == "table" and type(rawget(spec, "params")) == "table",
            "optimizer groups require a params array")
        if grouped then array_size(spec.params, "optimizer expects a dense parameter array") end
        local overrides = {}
        for key, value in next, spec do
            if key ~= "params" then overrides[key] = value end
        end
        local options = grouped and optimizer.options(settings, overrides) or settings
        if grouped and validate then validate(options) end
        local group = { parameters = {}, settings = options, uses_default_lr = overrides.lr == nil }
        groups[index] = group
        for _, value in ipairs(spec.params) do
            local state = tensor.state(value)
            assert(state and not tape.node(graph, value), "optimizer parameters must be leaf tensors")
            assert(state.buffer.dtype == "float32", "optimizer parameters must be float32")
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
        _groups = groups, _grouped = grouped, _update = update, _try_fused = try_fused }, { __index = methods })
end

local function copy_moment(value, parameter)
    local source, target = tensor.state(value), tensor.state(parameter)
    assert(source and source.buffer.dtype == "float32" and layout.same_shape(source.shape, target.shape),
        "optimizer moment must match its parameter shape and dtype")
    return value:to(target.buffer.device)
end

local function copy_state(state, parameter)
    return { step = state.step, first = copy_moment(state.first, parameter),
        second = copy_moment(state.second, parameter) }
end

function methods:state_dict()
    return tape.no_grad(function()
        local result = { kind = self._kind, settings = optimizer.options(self._settings), states = {} }
        for index, parameter in ipairs(self._parameters) do
            local state = self._state[parameter]
            result.states[index] = state and copy_state(state, parameter) or false
        end
        if self._grouped then
            result.groups = {}
            for index, group in ipairs(self._groups) do
                result.groups[index] = { count = #group.parameters, settings = optimizer.options(group.settings),
                    uses_default_lr = group.uses_default_lr }
            end
        end
        return result
    end)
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

function methods:prepare_load_state_dict(data)
    assert(type(data) == "table" and data.kind == self._kind, "optimizer kind mismatch")
    check_settings(self._settings, data.settings, "optimizer")
    assert(self._grouped == (data.groups ~= nil), "optimizer group layout mismatch")
    if self._grouped then
        local mismatch = "optimizer group count mismatch"
        assert(array_size(data.groups, mismatch) == #self._groups, mismatch)
        for index, group in ipairs(self._groups) do
            local saved, label = data.groups[index], "optimizer group " .. index
            assert(type(saved) == "table" and saved.count == #group.parameters, label .. " parameter count mismatch")
            assert(saved.uses_default_lr == group.uses_default_lr, label .. " learning rate inheritance mismatch")
            check_settings(group.settings, saved.settings, label)
        end
    end
    local mismatch = "optimizer parameter count mismatch"
    assert(array_size(data.states, mismatch) == #self._parameters, mismatch)
    local states = tape.no_grad(function()
        local result = {}
        for index, parameter in ipairs(self._parameters) do
            local state = data.states[index]
            if state ~= false then
                assert(self._kind == "AdamW" and type(state) == "table" and type(state.step) == "number"
                    and state.step >= 1 and state.step < 2^53 and state.step % 1 == 0, "invalid optimizer state")
                result[parameter] = copy_state(state, parameter)
            end
        end
        return result
    end)
    return function() self._state = states end
end

function methods:load_state_dict(data)
    self:prepare_load_state_dict(data)()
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

function methods:step(learning_rate)
    local override = learning_rate ~= nil and { lr = learning_rate } or nil
    if override then validate_option(self._settings, "lr", learning_rate) end
    local active = {}
    for _, group in ipairs(self._groups) do
        local settings = override and group.uses_default_lr and optimizer.options(group.settings, override) or group.settings
        for _, parameter in ipairs(group.parameters) do
            local grad = rawget(parameter, "grad")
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

    tape.no_grad(apply_updates, self, active)
end

return optimizer
