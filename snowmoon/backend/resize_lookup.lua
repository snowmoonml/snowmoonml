-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local memory = require("snowmoon.core.memory")
local tensor = require("snowmoon.core.tensor")

local resize_lookup = {}

function resize_lookup.forward(output, plan, inputs)
    local extent, size = plan.extent, plan.size
    local values = {}
    for index = 0, size - 1 do
        if plan.mode == "nearest" then
            values[index + 1] = math.min(extent - 1, math.floor((index + 0.5) * extent / size)) + 1
        else
            local coordinate
            if plan.align_corners then
                coordinate = size == 1 and 0 or index * (extent - 1) / (size - 1)
            else
                coordinate = (index + 0.5) * extent / size - 0.5
            end
            coordinate = math.max(0, math.min(extent - 1, coordinate))
            local first = math.floor(coordinate)
            if plan.kind == 0 then
                values[index + 1] = first + 1
            elseif plan.kind == 1 then
                values[index + 1] = math.min(first + 1, extent - 1) + 1
            else
                values[index + 1] = coordinate - first
            end
        end
    end
    local host = tensor.new(values, plan.shape, { device = "cpu", dtype = plan.dtype })
    local source = tensor.state(host)
    local bytes = source.count * dtype.resolve(plan.dtype).bytes
    memory.copy(output.buffer.data, output.buffer.device, source.buffer.data, "cpu", bytes, source.buffer)
end

return resize_lookup
