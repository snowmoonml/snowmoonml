-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local random = require("snowmoon.core.random")

-- Inputs in these tests are already representable in float32. Quantize with
-- arithmetic so the reference is independent of the runtime's bit encoding.
local function round_bfloat16(value)
    local magnitude = math.abs(value)
    if magnitude == 0 or magnitude == math.huge or value ~= value then return value end
    local _, exponent = math.frexp(magnitude)
    local spacing = math.ldexp(1, math.max(-133, exponent - 8))
    local scaled = magnitude / spacing
    local lower = math.floor(scaled)
    local fraction = scaled - lower
    if fraction > 0.5 or (fraction == 0.5 and lower % 2 ~= 0) then lower = lower + 1 end
    local rounded = lower * spacing
    if rounded == 2 ^ 128 then rounded = math.huge end
    return value < 0 and -rounded or rounded
end

local function assert_exact(actual, expected, label)
    if expected ~= expected then
        assert(actual ~= actual, label .. " lost NaN")
    elseif expected == 0 then
        assert(actual == 0 and 1 / actual == 1 / expected, label .. " changed zero sign")
    else
        assert(actual == expected, ("%s: expected %.10g, got %.10g"):format(label, expected, actual))
    end
end

local device = arg[1] or "cpu"
local values = {
    0.0, -0.0, math.huge, -math.huge, 0 / 0,
    1 + 2 ^ -8, 1 + 3 * 2 ^ -8, -(1 + 2 ^ -8), -(1 + 3 * 2 ^ -8),
    2 ^ -149, -2 ^ -149, 2 ^ -134, -2 ^ -134, 2 ^ -133, 3 * 2 ^ -134,
    2 ^ -126 - 2 ^ -134, 2 ^ -126 - 3 * 2 ^ -134,
    2 ^ 128 - 2 ^ 121, 2 ^ 128 - 2 ^ 120 - 2 ^ 104, 2 ^ 128 - 2 ^ 120,
}
local seed = 4853
local draw = random(seed)
for i = 1, 256 do
    local exponent = math.floor(draw() * 254) - 126
    local mantissa = math.floor(draw() * 2 ^ 23) + 2 ^ 23
    values[#values + 1] = (i % 2 == 0 and 1 or -1) * math.ldexp(mantissa, exponent - 23)
end

local padded = { 99 }
for _, value in ipairs(values) do
    padded[#padded + 1] = value
    padded[#padded + 1] = 83
end
local source = sm.tensor(padded, nil, { device = device }):slice(1, 2, #padded, 2)
local rounded = source:cast("bfloat16")
local restored = rounded:cast("float32"):to("cpu")
local from_values = sm.tensor(values, nil, { device = device, dtype = "bfloat16" }):to("cpu")
assert(rounded:dtype() == "bfloat16" and rounded:device() == device and restored:dtype() == "float32")
for i, value in ipairs(values) do
    local expected = round_bfloat16(value)
    local label = ("bfloat16 seed %d case %d"):format(seed, i)
    assert_exact(restored:get(i), expected, label .. " strided cast")
    assert_exact(from_values:get(i), expected, label .. " constructor")
end

local input = { 1 + 3 * 2 ^ -8, -1.09375, 0.125, 1.2890625, -0.9921875, 2.0390625 }
local weights = { 0.82421875, 1.00390625, -0.6689453125, 0.9375, 1.078125, -1.12890625 }
local lhs = sm.tensor(input, { 3, 2 }, { device = device }):cast("bfloat16"):transpose(1, 2)
local rhs = sm.tensor(weights, { 3, 2 }, { device = device }):cast("bfloat16")
local expected = {}
for row = 1, 2 do
    for column = 1, 2 do
        local value = 0
        for k = 1, 3 do
            local first = 2 * (k - 1)
            value = value + round_bfloat16(input[first + row]) * round_bfloat16(weights[first + column])
        end
        expected[#expected + 1] = value
    end
end
local product = lhs:matmul(rhs)
assert(product:dtype() == "float32" and product:device() == device)
check.tensor(product:to("cpu"), { 2, 2 }, expected, 1e-6)
print(("PASS %s: %d bfloat16 conversions and strided matmul against arithmetic reference"):format(device, #values))
