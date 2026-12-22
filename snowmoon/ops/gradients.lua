-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local gradients = {}

function gradients.save_other(parents)
    if parents[1] and parents[2] then
        return { 1, 2 }
    end
    return { parents[1] and 2 or 1 }
end

function gradients.to_shape(value, target)
    local shape = tensor.state(value).shape
    while #shape > #target do
        value = registry.call("sum", value, 1)
        shape = tensor.state(value).shape
    end
    for axis, extent in ipairs(target) do
        if extent == 1 and shape[axis] ~= 1 then
            value = registry.call("sum", value, axis, true)
        end
    end
    assert(layout.same_shape(tensor.state(value).shape, target), "gradient shape does not match its input")
    return value
end

function gradients.reshape(value, shape)
    local state = tensor.state(value)
    if not layout.is_contiguous(state) then
        value = registry.call("mul", value, 1)
    end
    return registry.call("reshape", value, shape)
end

function gradients.reduced_shape(value, plan)
    if plan.axes and #plan.axes > 0 and not plan.keepdim then
        return gradients.reshape(value, plan.kept_shape)
    end
    if plan.axis and not plan.keepdim then
        local shape = layout.copy(tensor.state(value).shape)
        table.insert(shape, plan.axis, 1)
        return gradients.reshape(value, shape)
    end
    return value
end

return gradients
