-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local op = require("snowmoon.ops.registry").call

local comparisons = {}

function comparisons.gt(left, right)
    return op("lt", right, left)
end

function comparisons.ge(left, right)
    return op("le", right, left)
end

function comparisons.ne(left, right)
    return op("sub", 1, op("eq", left, right))
end

return comparisons
