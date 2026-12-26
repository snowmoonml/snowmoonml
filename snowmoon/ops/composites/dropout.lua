-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.dropout")
local cuda = require("snowmoon.backend.cuda.dropout")
local capture = require("snowmoon.core.capture")
local plan = require("snowmoon.ops.dropout_plan")
local prng = require("snowmoon.core.prng")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

registry.define{
    name = "dropout", arity = 1, parameters = 2, internal = true, float64 = true, higher_order = true,
    shape = function(inputs, probability, seed)
        return plan.seeded(inputs[1].shape, probability, seed, inputs[1].buffer.dtype)
    end,
    forward = { cpu = cpu.seeded, cuda = cuda.seeded },
    jvp = function(d, _, config) return registry.call("dropout", d[1], config.probability, config.seed) end,
    backward = function(g, node)
        return registry.call("dropout", g, node.plan.probability, node.plan.seed)
    end,
}

registry.define{
    name = "philox_dropout", arity = 1, parameters = 4, internal = true, float64 = true, higher_order = true,
    shape = function(inputs, probability, low, high, position)
        local config = plan.make(inputs[1].shape, probability, inputs[1].buffer.dtype)
        config.key_low, config.key_high, config.position = low, high, position
        return config
    end,
    forward = { cpu = cpu.philox, cuda = cuda.philox },
    jvp = function(d, _, config)
        return registry.call("philox_dropout", d[1], config.probability, config.key_low, config.key_high, config.position)
    end,
    backward = function(g, node)
        local config = node.plan
        return registry.call("philox_dropout", g, config.probability, config.key_low, config.key_high, config.position)
    end,
}

local function dropout(input, probability, source)
    if type(source) == "number" or source == nil then
        return registry.call("dropout", input, probability, source)
    end
    plan.validate_probability(probability)
    local state = tensor.state(input)
    local format = state and state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "dropout expects a float32, float64, or bfloat16 tensor")
    local count = probability == 0 and 0 or state.count
    local record, transform = capture.current()
    if record then
        if transform ~= "sm.jit" and transform ~= "ONNX export" then capture.require_eager("keyed dropout") end
        assert(prng.is_key(source), "dropout inside sm.jit requires an immutable random key")
        if count == 0 then return input end
        local result = tensor.symbolic(state.shape, state.buffer.device, format)
        record("keyed_dropout", result, nil, input, probability, source)
        return result
    end
    local low, high, position, stream, next_position = prng.reserve(source, math.ceil(count / 4))
    if count == 0 then return input end
    local value = format == "bfloat16" and input:cast("float32") or input
    local output = registry.call("philox_dropout", value, probability, low, high, position)
    if format == "bfloat16" then output = output:cast("bfloat16") end
    if stream then stream.position = next_position end
    return output
end

return registry.register_extension("keyed_dropout", dropout)
