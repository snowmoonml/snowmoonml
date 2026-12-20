local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")
local op = registry.call

local function reduction_axes(axis, rank)
    if type(axis) ~= "table" then
        if axis ~= nil then layout.index(axis, rank, "dimension") end
        return nil
    end
    local axes, selected, length = {}, {}, #axis
    for key, dimension in pairs(axis) do
        layout.index(key, length, "axis list index")
        layout.index(dimension, rank, "dimension")
        assert(not selected[dimension], "duplicate reduction dimension")
        selected[dimension] = true
        axes[#axes + 1] = dimension
    end
    assert(#axes == length, "expected a dense axis list")
    table.sort(axes)
    return axes, selected
end

local function reduce(name, value, axis, axes, keepdim)
    if not axes then return op(name, value, axis, keepdim) end
    for index = #axes, 1, -1 do
        value = op(name, value, axes[index], keepdim)
    end
    return value
end

-- Sum the maximum terms separately so FP32 addition preserves a small tail.
-- Subtracting the detached indicator keeps the derivative of every exp term.
local function shifted_log_sum(shifted, axis, axes)
    local maximum_terms = shifted:eq(0)
    local count = reduce("sum", maximum_terms, axis, axes, true)
    local tail = reduce("sum", shifted:exp() - maximum_terms, axis, axes, true)
    local no_max = count:eq(0)
    local safe_count = op("where", no_max, 1, count)
    local ordinary = op("where", no_max, tail, 1):log()
    local corrected = safe_count:log() + op("log1p", op("where", no_max, 0, tail) / safe_count)
    return op("where", no_max, ordinary, corrected)
end

local function logsumexp(value, axis, keepdim)
    local input = assert(tensor.state(value), "logsumexp expects a tensor")
    local kind = input.buffer.dtype
    assert(kind == "float32" or kind == "bfloat16", "logsumexp expects float32 or bfloat16")
    assert(keepdim == nil or type(keepdim) == "boolean", "keepdim must be a boolean")
    local axes, selected = reduction_axes(axis, #input.shape)
    if kind == "bfloat16" then value = value:cast("float32") end
    if axes and #axes == 0 then return value end
    if input.count == 0 then return reduce("sum", value, axis, axes, keepdim) - math.huge end

    local maximum = reduce("max", value:detach(), axis, axes, true)
    local shift = op("where", maximum:isfinite(), maximum, 0)
    local result = shifted_log_sum(value - shift, axis, axes) + shift
    if keepdim then return result end
    local shape = {}
    for dimension, extent in ipairs(input.shape) do
        if (selected and not selected[dimension]) or (not selected and axis and dimension ~= axis) then
            shape[#shape + 1] = extent
        end
    end
    return result:reshape(shape)
end

return { apply = logsumexp, shifted_log_sum = shifted_log_sum }
