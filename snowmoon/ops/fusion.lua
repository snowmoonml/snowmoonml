-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local broadcast = require("snowmoon.ops.broadcast")
local cpu = require("snowmoon.backend.cpu.fused")
local cuda = require("snowmoon.backend.cuda.fused")
local tensor = require("snowmoon.core.tensor")

local backends = { cpu = cpu, cuda = cuda.compile }

return function(program, leaves, shape, device, dtype)
    local kernel = backends[device](program, #leaves)
    return function(values)
        local inputs, strides = {}, {}
        for index, leaf in ipairs(leaves) do
            if leaf.slot then
                local input = tensor.state(values[leaf.slot])
                inputs[index], strides[index] = input, broadcast.to(input, shape)
            else
                inputs[index] = { scalar = leaf.scalar }
            end
        end
        local result = tensor.empty(shape, device, dtype)
        kernel(tensor.state(result), shape, inputs, strides)
        return result
    end
end
