-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
if device == "cuda" then assert(sm.cuda.is_available(), "CUDA is required for the CUDA nonzero tests") end

local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype })
end

local function coordinates(value, shape, expected)
    assert(value:device() == device and value:dtype() == "int64")
    check.tensor(value:to("cpu"), shape, expected)
end

local function fixed(input, capacity, expected, matches)
    local indices, count = input:nonzero({ capacity = capacity })
    coordinates(indices, { capacity, #input:shape() }, expected)
    coordinates(count, {}, { matches })
end

local mask = tensor({ false, true, false, true, false, true }, { 2, 3 }, "bool")
coordinates(sm.nonzero(mask), { 3, 2 }, { 1, 2, 2, 1, 2, 3 })
coordinates(mask:transpose(1, 2):nonzero(), { 3, 2 }, { 1, 2, 2, 1, 3, 2 })
coordinates(mask:slice(2, 2):nonzero(), { 2, 2 }, { 1, 1, 2, 2 })
coordinates(tensor({ 0, 1 }, { 1, 2 }):expand({ 3, 2 }):nonzero(), { 3, 2 }, { 1, 2, 2, 2, 3, 2 })
fixed(mask, 0, {}, 3)
fixed(mask, 2, { 1, 2, 2, 1 }, 3)
fixed(mask, 3, { 1, 2, 2, 1, 2, 3 }, 3)
fixed(mask, 4, { 1, 2, 2, 1, 2, 3, 0, 0 }, 3)

local no_elements = tensor({}, { 0, 3 }, "int64")
coordinates(no_elements:nonzero(), { 0, 2 }, {})
fixed(no_elements, 2, { 0, 0, 0, 0 }, 0)
coordinates(tensor({ 0, 0 }, nil, "int32"):nonzero(), { 0, 1 }, {})
coordinates(tensor({ true }, {}, "bool"):nonzero(), { 1, 0 }, {})
coordinates(tensor({ false }, {}, "bool"):nonzero(), { 0, 0 }, {})
fixed(tensor({ true }, {}, "bool"), 3, {}, 1)
fixed(tensor({ false }, {}, "bool"), 0, {}, 0)

for _, dtype in ipairs({ "float32", "bfloat16" }) do
    local numbers = tensor({ -0.0, 2, math.huge, 0 / 0, 0, -math.huge }, nil, dtype)
    coordinates(numbers:nonzero(), { 4, 1 }, { 2, 3, 4, 6 })
    fixed(numbers, 5, { 2, 3, 4, 6, 0 }, 4)
end
coordinates(tensor({ 0LL, -9223372036854775807LL - 1LL, 9007199254740993LL, 0LL },
    nil, "int64"):nonzero(), { 2, 1 }, { 2, 3 })

local shape = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3 }
local expected = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3 }
local high_rank = tensor({ 0, 0, 1 }, shape)
coordinates(high_rank:nonzero(), { 1, #shape }, expected)
fixed(high_rank, 1, expected, 1)

-- More than 128 tiles exercise the hierarchical CUDA scan.
local values, hits = {}, {}
local rows, columns = 133, 131
for row = 1, rows do
    for column = 1, columns do
        local selected = ((row - 1) * columns + column) % 19 == 0 or column == 131
        values[#values + 1] = selected
        if selected then
            hits[#hits + 1] = row
            hits[#hits + 1] = column
        end
    end
end
local multiblock = tensor(values, { rows, columns }, "bool")
coordinates(multiblock:nonzero(), { #hits / 2, 2 }, hits)
fixed(multiblock, 2, { hits[1], hits[2], hits[3], hits[4] }, #hits / 2)
local padded = { unpack(hits) }
padded[#padded + 1] = 0
padded[#padded + 1] = 0
fixed(multiblock, #hits / 2 + 1, padded, #hits / 2)

local trace = sm.jit(function(input)
    return input:nonzero({ capacity = 2 })
end)
local first, first_count = trace(mask)
local second, second_count = trace(tensor({ false, false, false, false, true, false }, { 2, 3 }, "bool"))
local third, third_count = trace(tensor({ false, false, false, false, false, false }, { 2, 3 }, "bool"))
coordinates(first, { 2, 2 }, { 1, 2, 2, 1 })
coordinates(first_count, {}, { 3 })
coordinates(second, { 2, 2 }, { 2, 2, 0, 0 })
coordinates(second_count, {}, { 1 })
coordinates(third, { 2, 2 }, { 0, 0, 0, 0 })
coordinates(third_count, {}, { 0 })
local dynamic = sm.jit(function(input) return input:nonzero() end)
check.fails("nonzero without a capacity is unavailable inside sm.jit", function() dynamic(mask) end)
check.fails("nonzero expects a tensor", function() sm.nonzero({}) end)
check.fails("non-negative integer", function() sm.nonzero(mask, { capacity = -1 }) end)
check.fails("non-negative integer", function() sm.nonzero(mask, { capacity = 0.5 }) end)
check.fails("unknown nonzero option", function() sm.nonzero(mask, { size = 1 }) end)

-- RetinaNet selects foreground anchors, then gathers their boxes.
local matched = tensor({ -1, 2, -2, 1 })
local boxes = tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 }, { 4, 4 }):requires_grad_()
local function foreground(value)
    return sm.nonzero(sm.le(1, value)):select(2, 1)
end
local foreground_ids = foreground(matched)
coordinates(foreground_ids, { 2 }, { 2, 4 })
local gathered = boxes:gather(1, foreground_ids:reshape({ 2, 1 }):expand({ 2, 4 }))
check.tensor(gathered:to("cpu"), { 2, 4 }, { 5, 6, 7, 8, 13, 14, 15, 16 })
gathered:sum():backward()
check.tensor(boxes.grad:to("cpu"), { 4, 4 }, { 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1 })
local no_foreground = foreground(tensor({ -1, -2, -1, -2 }))
coordinates(no_foreground, { 0 }, {})
check.tensor(boxes:gather(1, no_foreground:reshape({ 0, 1 }):expand({ 0, 4 })):to("cpu"), { 0, 4 }, {})

print("PASS " .. device .. " nonzero ordering, capacity and counts, strided views, JIT, and foreground gather")
