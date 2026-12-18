local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local optimizer = {}
local methods = {}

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
        assert(defaults[name] ~= nil, "unknown optimizer option: " .. tostring(name))
        assert(type(value) == "number" and value >= 0 and value < math.huge,
            name .. " must be a finite non-negative number")
        settings[name] = value
    end
    return settings
end

function optimizer.new(parameters, kind, settings, update, try_fused)
    assert(type(parameters) == "table", "optimizer expects a parameter array")
    local unique, seen, count, length = {}, {}, 0, #parameters
    for index in next, parameters do
        assert(type(index) == "number" and index >= 1 and index <= length and index % 1 == 0,
            "optimizer expects a dense parameter array")
        count = count + 1
    end
    assert(count == length, "optimizer expects a dense parameter array")
    local graph = tape.graph()
    for _, value in ipairs(parameters) do
        local state = tensor.state(value)
        assert(state and not tape.node(graph, value), "optimizer parameters must be leaf tensors")
        assert(state.buffer.dtype == "float32", "optimizer parameters must be float32")
        if not seen[value] then
            seen[value] = true
            unique[#unique + 1] = value
        end
    end
    return setmetatable({ _parameters = unique, _kind = kind, _settings = settings, _state = {},
        _update = update, _try_fused = try_fused },
        { __index = methods })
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
        local settings, states = {}, {}
        for name, value in pairs(self._settings) do settings[name] = value end
        for index, parameter in ipairs(self._parameters) do
            local state = self._state[parameter]
            states[index] = state and copy_state(state, parameter) or false
        end
        return { kind = self._kind, settings = settings, states = states }
    end)
end

function methods:parameters()
    return layout.copy(self._parameters)
end

function methods:prepare_load_state_dict(data)
    assert(type(data) == "table" and data.kind == self._kind, "optimizer kind mismatch")
    assert(type(data.settings) == "table", "missing optimizer settings")
    for name, value in pairs(self._settings) do
        assert(data.settings[name] == value, "optimizer setting mismatch: " .. name)
    end
    for name in pairs(data.settings) do assert(self._settings[name] ~= nil, "unknown optimizer setting: " .. name) end
    assert(type(data.states) == "table" and #data.states == #self._parameters, "optimizer parameter count mismatch")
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

local function apply_updates(self, active, settings)
    if self._try_fused and self._try_fused(active, self._state, settings) then return end
    for _, entry in ipairs(active) do
        local parameter = entry.parameter
        entry.delta, entry.state = self._update(parameter, entry.gradient, self._state[parameter], settings)
    end
    for _, entry in ipairs(active) do
        entry.parameter:sub_(entry.delta)
        self._state[entry.parameter] = entry.state
    end
end

function methods:step(learning_rate)
    local settings = self._settings
    if learning_rate ~= nil then settings = optimizer.options(settings, { lr = learning_rate }) end
    local active = {}
    for _, parameter in ipairs(self._parameters) do
        local grad = rawget(parameter, "grad")
        if grad ~= nil then
            tape.assert_writes_allowed(parameter)
            local target = tensor.state(parameter)
            local source = assert(tensor.state(grad), "optimizer gradient must be a tensor")
            assert(layout.same_shape(target.shape, source.shape), "optimizer gradient shape must match parameter")
            assert(target.buffer.device == source.buffer.device and target.buffer.dtype == source.buffer.dtype,
                "optimizer gradient device and dtype must match parameter")
            tensor.assert_writable(target)
            active[#active + 1] = { parameter = parameter, gradient = grad }
        end
    end

    tape.no_grad(apply_updates, self, active, settings)
end

return optimizer
