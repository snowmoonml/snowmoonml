-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local registry = require("snowmoon.ops.registry")
local cpu = require("snowmoon.backend.cpu.rope")
local cuda = require("snowmoon.backend.cuda.rope")

registry.define{
    name = "rope_tables", arity = 1, parameters = 6, internal = true, bfloat16 = true, integer = true,
    shape = function(inputs, width, base, time, offset, explicit, scaling)
        local positions = inputs[1]
        local batched = explicit and #positions.shape == 2
        assert(type(scaling) == "number" and scaling > 0 and scaling < math.huge,
            "rope_tables scaling must be positive and finite")
        return { shape = batched and { positions.shape[1], time, width } or { time, width },
            dtype = "float32", stop_gradient = true, explicit = explicit, width = width, base = base,
            time = time, offset = offset, scaling = scaling,
            batch_stride = batched and positions.strides[1] or 0,
            time_stride = explicit and positions.strides[#positions.shape] or 0 }
    end,
    forward = { cpu = cpu, cuda = cuda },
}

return function(anchor, width, base, time, offset, explicit, scaling)
    return registry.call("rope_tables", anchor, width, base, time, offset, explicit, scaling or 1)
end
