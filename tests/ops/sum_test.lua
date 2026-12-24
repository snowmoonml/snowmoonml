-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local x = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }):transpose(1, 2)
check.tensor(x:sum(), {}, { 21 })
check.tensor(x:sum(2), { 3 }, { 5, 7, 9 })
check.tensor(x:sum(1, true), { 1, 2 }, { 6, 15 })
check.tensor(x:sum(nil, true), { 1, 1 }, { 21 })
check.tensor(sm.tensor({}, { 2, 0 }):sum(2), { 2 }, { 0, 0 })
check.tensor(sm.tensor({}, { 2, 0 }):sum(1), { 0 }, {})
check.tensor(sm.tensor({ 4 }, {}):sum(), {}, { 4 })
check.fails("dimension out of range", function() x:sum(3) end)
check.gradient(function(a) return a:sum(2) end, { x })
check.gradient(function(a) return a:sum(1, true) end, { x })
check.gradient(sm.sum, { x })

do
    -- Exercise contiguous and strided rank-1/2/3 reduction loops plus the
    -- generic fallback with independent row-major expectations.
    local values = {}
    for index = 1, 24 do values[index] = index end
    local base = sm.tensor(values, { 2, 3, 4 })
    local transposed = base:transpose(1, 3) -- logical shape { 4, 3, 2 }
    check.tensor(transposed:sum(3), { 4, 3 }, { 14, 22, 30, 16, 24, 32, 18, 26, 34, 20, 28, 36 })
    check.tensor(transposed:sum({ 2, 3 }), { 4 }, { 66, 72, 78, 84 })
    check.tensor(transposed:sum(nil, true), { 1, 1, 1 }, { 300 })
    check.tensor(transposed:sum(), {}, { 300 })
    check.tensor(transposed:sum(3, true), { 4, 3, 1 }, { 14, 22, 30, 16, 24, 32, 18, 26, 34, 20, 28, 36 })
    local sliced = base:slice(3, 1, 4, 2) -- logical shape { 2, 3, 2 }
    check.tensor(sliced:sum(3), { 2, 3 }, { 4, 12, 20, 28, 36, 44 })
    check.tensor(sliced:sum({ 1, 2 }), { 2 }, { 66, 78 })
    check.tensor(sliced:sum(), {}, { 144 })

    local rank4 = sm.tensor(values, { 2, 2, 2, 3 }):transpose(1, 4) -- { 3, 2, 2, 2 }
    check.tensor(rank4:sum(4), { 3, 2, 2 }, { 14, 20, 26, 32, 16, 22, 28, 34, 18, 24, 30, 36 })
    check.tensor(rank4:sum({ 2, 3 }), { 3, 2 }, { 22, 70, 26, 74, 30, 78 })
    check.tensor(rank4:sum(), {}, { 300 })
    check.tensor(rank4:sum(nil, true), { 1, 1, 1, 1 }, { 300 })

    local empty = sm.tensor({}, { 2, 0, 3 })
    check.tensor(empty:sum(2), { 2, 3 }, { 0, 0, 0, 0, 0, 0 })
    check.tensor(empty:sum(3), { 2, 0 }, {})
    check.tensor(empty:sum(1), { 0, 3 }, {})
    check.tensor(empty:sum(), {}, { 0 })

    local double = base:cast("float64")
    local double_sum = double:transpose(1, 3):sum({ 2, 3 })
    assert(double_sum:dtype() == "float64")
    check.tensor(double_sum, { 4 }, { 66, 72, 78, 84 }, 1e-12)
end
