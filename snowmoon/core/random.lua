-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local modulus = 2147483647

return function(seed)
    assert(type(seed) == "number" and seed >= 1 and seed < modulus and seed % 1 == 0,
        "seed must be an integer between 1 and 2147483646")
    local state = seed
    local function draw()
        state = (state * 48271) % modulus
        return state / modulus
    end
    return draw, function() return state end
end
