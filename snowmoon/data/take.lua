-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local slice = require("snowmoon.data.slice")

return function(source, count)
    assert(type(count) == "number" and count >= 0 and count < 2^53 and count % 1 == 0,
        "take source count must be a non-negative exact integer")
    return slice(source, { offset = 0, limit = count })
end
