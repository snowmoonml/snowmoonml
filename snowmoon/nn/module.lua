local tensor = require("snowmoon.core.tensor")

local methods = {}
local metatable = {
    __index = methods,
    __call = function(self, ...) return self:forward(...) end,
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
        result[index], count = value, count + 1
    end
    assert(count == length, label .. " must be a dense array")
    return result
end

local function collect(module, result, seen_modules, seen_parameters)
    if seen_modules[module] then return end
    seen_modules[module] = true
    for _, parameter in ipairs(module._parameters) do
        if not seen_parameters[parameter] then
            seen_parameters[parameter] = true
            result[#result + 1] = parameter
        end
    end
    for _, child in ipairs(module._children) do
        collect(child, result, seen_modules, seen_parameters)
    end
end

function methods:parameters()
    local result = {}
    collect(self, result, {}, {})
    return result
end

return function(forward, parameters, children)
    assert(type(forward) == "function", "Module expects a forward function")
    return setmetatable({
        forward = forward,
        _parameters = copy_list(parameters, tensor.state, "parameters"),
        _children = copy_list(children, is_module, "children"),
    }, metatable)
end
