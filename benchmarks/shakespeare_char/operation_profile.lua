local ffi = require("ffi")
local tape = require("snowmoon.autograd.tape")

ffi.cdef[[
void snowmoon_range_push(const char *name);
void snowmoon_range_pop(void);
]]

return function(library)
    local nvtx = ffi.load(library)
    local profile = { active = false }
    local group

    local function close_range(previous, ok, ...)
        nvtx.snowmoon_range_pop()
        group = previous
        if not ok then error(..., 0) end
        return ...
    end

    function profile.wrap(name, fn)
        local label = name == "backward" and "sm.backward.other" or "sm.forward." .. name
        return function(...)
            if not profile.active then return fn(...) end
            local previous = group
            group = name
            nvtx.snowmoon_range_push(label)
            return close_range(previous, pcall(fn, ...))
        end
    end

    local record = tape.record
    local definitions = {}
    tape.record = function(definition, result, ...)
        record(definition, result, ...)
        if not profile.active or not group or group == "backward" then return end
        local node = tape.node(tape.graph(), result)
        if not node then return end
        local by_group = definitions[definition]
        if not by_group then
            by_group = {}
            definitions[definition] = by_group
        end
        if not by_group[group] then
            local label = "sm.backward." .. group
            by_group[group] = setmetatable({ backward = function(...)
                nvtx.snowmoon_range_push(label)
                return close_range(group, pcall(definition.backward, ...))
            end }, { __index = definition })
        end
        node.definition = by_group[group]
    end
    return profile
end
