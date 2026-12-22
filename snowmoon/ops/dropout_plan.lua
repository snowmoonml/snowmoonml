-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")

local plan = {}

function plan.validate_probability(probability)
    assert(type(probability) == "number" and probability >= 0 and probability < 1,
        "dropout probability must be in [0, 1)")
end

function plan.make(shape, probability)
    plan.validate_probability(probability)
    return { shape = shape, threshold = math.floor(probability * 2^32),
        scale = dtype.scalar(1 / (1 - probability)), probability = probability }
end

function plan.seeded(shape, probability, seed)
    local result = plan.make(shape, probability)
    assert(type(seed) == "number" and seed >= 0 and seed < 2^32 and seed % 1 == 0,
        "dropout seed must be an unsigned 32-bit integer")
    result.seed = seed
    return result
end

return plan
