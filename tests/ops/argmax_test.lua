-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

if arg[1] == "cuda" then
    local width = 1027
    local values = {}
    for index = 1, 4 * width do values[index] = -math.huge end
    values[width + 19], values[width + 850] = 7, 7
    values[2 * width + 33], values[2 * width + 70] = 0 / 0, 0 / 0
    local rows = sm.tensor(values, { 4, width }, { device = "cuda" }):slice(1, 2, 4)
    check.tensor(rows:argmax(2, true, "int32"), { 3, 1 }, { 19, 33, 1 })
    check.tensor(rows:argmax(), {}, { width + 33 })
    check.tensor(rows:cast("bfloat16"):argmax(2), { 3 }, { 19, 33, 1 })
end

local x = sm.tensor({ 2, 7, 7, 9, 3, 1 }, { 2, 3 }):requires_grad_()
local flat = sm.argmax(x)
assert(flat:dtype() == "int64" and flat:device() == x:device() and not flat:requires_grad())
check.tensor(flat, {}, { 4 })
check.tensor(x:argmax(nil, true), { 1, 1 }, { 4 })
check.tensor(x:transpose(1, 2):argmax(), {}, { 2 })

local predictions = x:argmax(2, true, "int32")
assert(predictions:dtype() == "int32")
check.tensor(predictions, { 2, 1 }, { 2, 1 })
check.tensor(x:gather(2, predictions), { 2, 1 }, { 7, 9 })
check.tensor(x:transpose(1, 2):argmax(1), { 2 }, { 2, 1 })
check.tensor(x:slice(2, 2, 3):argmax(2), { 2 }, { 1, 1 })

check.tensor(sm.tensor({ -math.huge, -math.huge }):argmax(), {}, { 1 })
check.tensor(sm.tensor({ 4, 0 / 0, math.huge, 0 / 0 }):argmax(), {}, { 2 })
check.tensor(sm.tensor({ 4 }, {}):argmax(), {}, { 1 })
check.tensor(sm.tensor({}, { 0, 3 }):argmax(2), { 0 }, {})
check.fails("non-empty reduction", function() sm.tensor({}, { 0, 3 }):argmax(1) end)
check.fails("out of range", function() x:argmax(3) end)
check.fails("keepdim must be a boolean", function() x:argmax(2, "int32") end)
check.fails("output dtype must be int32 or int64", function() x:argmax(2, false, "float32") end)
local wide = sm.tensor({}, { 0, 2^31 })
check.fails("index may exceed int32", function() wide:argmax(2, false, "int32") end)
check.tensor(wide:argmax(2), { 0 }, {})

check.tensor(x:cast("bfloat16"):argmax(2), { 2 }, { 2, 1 })
check.tensor(sm.indices({ -5, -2, -2 }):argmax(), {}, { 2 })
local large = sm.indices({ 9007199254740992LL, 9007199254740993LL }, nil, { dtype = "int64" })
check.tensor(large:argmax(), {}, { 2 })
local high_rank = sm.tensor({ 3, 5 }, { 1, 1, 1, 1, 1, 1, 1, 1, 2 })
check.tensor(high_rank:argmax(9, true), { 1, 1, 1, 1, 1, 1, 1, 1, 1 }, { 2 })
check.tensor(high_rank:argmax(), {}, { 2 })

local compiled = sm.jit(function(input) return input:argmax(2, false, "int32") end)
local replay = compiled(x)
assert(replay:dtype() == "int32")
check.tensor(replay, { 2 }, { 2, 1 })
check.tensor(compiled(sm.tensor({ 7, 2, 7, 1, 3, 9 }, { 2, 3 })), { 2 }, { 1, 3 })

do
    local values = { 1, 4, 2, 9, 3, 7, 5, 8, 6, 0, 4, 7 }
    local base = sm.tensor(values, { 2, 2, 3 })
    local transposed = base:transpose(1, 3) -- { 3, 2, 2 }
    local contiguous = transposed:contiguous()
    check.tensor(transposed:argmax(3), { 3, 2 }, contiguous:argmax(3):to_table({ flat = true }))
    check.tensor(transposed:argmax(nil), {}, contiguous:argmax():to_table({ flat = true }))
    check.tensor(base:argmin(3), { 2, 2 }, base:contiguous():argmin(3):to_table({ flat = true }))
    check.tensor(base:argmin(3, true, "int32"), { 2, 2, 1 }, { 1, 2, 1, 1 })
    local transposed = base:transpose(1, 3)
    check.tensor(transposed:argmin(2), { 3, 2 }, transposed:contiguous():argmin(2):to_table({ flat = true }))
end
