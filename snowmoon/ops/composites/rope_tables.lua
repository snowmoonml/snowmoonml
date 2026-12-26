-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local registry = require("snowmoon.ops.registry")
local rope_scaling = require("snowmoon.ops.composites.rope_scaling")
local cpu = require("snowmoon.backend.cpu.rope")
local cuda = require("snowmoon.backend.cuda.rope")

registry.define{
    name = "rope_tables", arity = 1, parameters = 14, internal = true, bfloat16 = true, float64 = true, integer = true,
    shape = function(inputs, width, base, time, offset, explicit, scaling, yarn_mode,
        yarn_factor, yarn_original, yarn_beta_fast, yarn_beta_slow, yarn_truncate, yarn_attention, format_code)
        local positions = inputs[1]
        local batched = explicit and #positions.shape == 2
        assert(type(scaling) == "number" and scaling > 0 and scaling < math.huge,
            "rope_tables scaling must be positive and finite")
        local yarn = yarn_mode == 1
        assert(format_code == nil or format_code == 0 or format_code == 1,
            "rope_tables dtype code must be 0 or 1")
        local plan = {
            dtype = format_code == 1 and "float64" or "float32", stop_gradient = true,
            explicit = explicit, width = width, base = base,
            time = time, offset = offset, scaling = scaling, yarn = yarn,
            batch_stride = batched and positions.strides[1] or 0,
            time_stride = explicit and positions.strides[#positions.shape] or 0,
        }
        if yarn then
            assert(type(yarn_factor) == "number" and yarn_factor >= 1 and yarn_factor < math.huge,
                "rope_tables yarn factor must be finite and at least 1")
            assert(type(yarn_original) == "number" and yarn_original >= 1 and yarn_original < 2^53
                and yarn_original % 1 == 0,
                "rope_tables yarn original_max_position_embeddings must be a positive exact integer")
            assert(type(yarn_beta_fast) == "number" and yarn_beta_fast > 0 and yarn_beta_fast < math.huge,
                "rope_tables yarn beta_fast must be positive and finite")
            assert(type(yarn_beta_slow) == "number" and yarn_beta_slow > 0 and yarn_beta_slow < math.huge,
                "rope_tables yarn beta_slow must be positive and finite")
            assert(yarn_beta_fast >= yarn_beta_slow,
                "rope_tables yarn beta_fast must be at least beta_slow")
            assert(yarn_truncate == 0 or yarn_truncate == 1,
                "rope_tables yarn truncate must be a boolean")
            assert(type(yarn_attention) == "number" and yarn_attention > 0 and yarn_attention < math.huge,
                "rope_tables yarn attention_factor must be positive and finite")
            local low, high = rope_scaling.yarn_range({
                original_max_position_embeddings = yarn_original,
                beta_fast = yarn_beta_fast, beta_slow = yarn_beta_slow,
                truncate = yarn_truncate == 1,
            }, base, width)
            plan.yarn_factor = yarn_factor
            plan.low = low
            plan.high = high
            plan.attention = yarn_attention
        end
        plan.shape = batched and { positions.shape[1], time, width } or { time, width }
        return plan
    end,
    forward = { cpu = cpu, cuda = cuda },
}

return function(anchor, width, base, time, offset, explicit, scaling, yarn, format_code)
    format_code = format_code or 0
    if yarn == nil then
        return registry.call("rope_tables", anchor, width, base, time, offset, explicit, scaling or 1,
            0, 1, 1, 32, 1, 1, 1, format_code)
    end
    return registry.call("rope_tables", anchor, width, base, time, offset, explicit, 1,
        1, yarn.factor, yarn.original_max_position_embeddings, yarn.beta_fast, yarn.beta_slow,
        yarn.truncate and 1 or 0, yarn.attention_factor, format_code)
end
