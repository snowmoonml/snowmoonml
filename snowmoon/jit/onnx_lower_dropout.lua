-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu_dropout = require("snowmoon.backend.cpu.dropout")
local dropout_plan = require("snowmoon.ops.dropout_plan")
local prng = require("snowmoon.core.prng")
local tensor = require("snowmoon.core.tensor")

local dropout = { kinds = { dropout = true, keyed_dropout = true } }

function dropout.translate(env, kind, args, output)
    local math_arg, emit, initializer = env.math_arg, env.emit, env.initializer

    local source = math_arg(1, output.dtype)
    assert(output.dtype == "float32" or output.dtype == "float64",
        "ONNX deterministic dropout requires float32 or float64 output")
    local probability = args[2]
    local config
    if kind == "dropout" then
        local seed = args[3]
        assert(type(seed) == "number" and seed >= 0 and seed < 4294967296 and seed % 1 == 0,
            "ONNX dropout requires an explicit 32-bit integer seed")
        config = dropout_plan.seeded(output.shape, probability, seed, output.dtype)
    else
        local key = args[3]
        assert(prng.is_key(key) and not prng.is_symbolic_key(key),
            "ONNX keyed dropout requires an explicit immutable random key")
        local low, high = prng.key_words(key)
        config = dropout_plan.make(output.shape, probability, output.dtype)
        config.key_low, config.key_high, config.position = low, high, 0
    end
    local ones = tensor.full(output.shape, 1, { dtype = output.dtype })
    local mask = tensor.empty(output.shape, "cpu", output.dtype)
    if kind == "dropout" then
        cpu_dropout.seeded(tensor.state(mask), config, { tensor.state(ones) })
    else
        cpu_dropout.philox(tensor.state(mask), config, { tensor.state(ones) })
    end
    emit("Mul", { source, initializer(mask) }, output)
end

return dropout
