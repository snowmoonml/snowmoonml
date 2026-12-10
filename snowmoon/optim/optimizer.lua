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

function optimizer.new(parameters, settings, update)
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
    return setmetatable({ _parameters = unique, _settings = settings, _state = {}, _update = update },
        { __index = methods })
end

function methods:zero_grad()
    for _, parameter in ipairs(self._parameters) do
        rawset(parameter, "grad", nil)
    end
end

local function apply_updates(self, active)
    for _, entry in ipairs(active) do
        local parameter = entry.parameter
        entry.delta, entry.state = self._update(parameter, entry.gradient, self._state[parameter], self._settings)
    end
    for _, entry in ipairs(active) do
        entry.parameter:sub_(entry.delta)
        self._state[entry.parameter] = entry.state
    end
end

function methods:step()
    local active = {}
    for _, parameter in ipairs(self._parameters) do
        local grad = rawget(parameter, "grad")
        if grad ~= nil then
            local target = tensor.state(parameter)
            local source = assert(tensor.state(grad), "optimizer gradient must be a tensor")
            assert(layout.same_shape(target.shape, source.shape), "optimizer gradient shape must match parameter")
            assert(target.buffer.device == source.buffer.device and target.buffer.dtype == source.buffer.dtype,
                "optimizer gradient device and dtype must match parameter")
            tensor.assert_writable(target)
            active[#active + 1] = { parameter = parameter, gradient = grad }
        end
    end

    tape.no_grad(apply_updates, self, active)
end

return optimizer
