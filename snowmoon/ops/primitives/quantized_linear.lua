-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.quantized_linear")
local cuda = require("snowmoon.backend.cuda.quantized_linear")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")

local function geometry(features, outputs, bits, group_size)
    layout.index(features, 2^53 - 1, "input features")
    layout.index(outputs, 2^53 - 1, "output features")
    assert(bits == 4 or bits == 8, "quantized Linear bits must be 4 or 8")
    if group_size == nil then group_size = bits == 4 and 64 or features end
    layout.index(group_size, 2^53 - 1, "group size")
    group_size = math.min(group_size, features)
    local per_word = 32 / bits
    return { bits = bits, group_size = group_size, per_word = per_word,
        features = features, outputs = outputs,
        words = math.ceil(features / per_word), groups = math.ceil(features / group_size) }
end

registry.define{
    name = "quantized_linear", arity = 3, parameters = 2, internal = true, mixed_dtypes = true,
    shape = function(inputs, bits, group_size)
        local input, packed, scales = unpack(inputs)
        local rank = #input.shape
        assert(rank >= 1 and input.buffer.dtype == "float32", "quantized Linear requires a float32 input")
        local plan = geometry(input.shape[rank], packed.shape[1], bits, group_size)
        assert(packed.buffer.dtype == "int32" and layout.same_shape(packed.shape, { plan.outputs, plan.words })
            and scales.buffer.dtype == "float32" and layout.same_shape(scales.shape, { plan.outputs, plan.groups }),
            "quantized Linear buffers do not match the input")
        assert(layout.is_contiguous(packed) and packed.offset == 0
            and layout.is_contiguous(scales) and scales.offset == 0, "quantized Linear buffers must be contiguous")
        local batch_shape, batch_strides = {}, {}
        for axis = 1, rank - 1 do
            batch_shape[axis], batch_strides[axis] = input.shape[axis], input.strides[axis]
        end
        local shape = layout.copy(batch_shape)
        shape[rank] = plan.outputs
        local _, samples = layout.contiguous(batch_shape)
        plan.shape, plan.batch_shape, plan.batch_strides = shape, batch_shape, batch_strides
        plan.samples, plan.input_stride = samples, input.strides[rank]
        return plan
    end,
    forward = { cpu = cpu.forward, cuda = cuda },
}

return geometry
