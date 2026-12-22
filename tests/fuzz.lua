-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local reference = require("tests.reference")
local random = require("snowmoon.core.random")

local device = arg[4] or "cpu"
assert(device == "cpu" or device == "cuda", "expected cpu or cuda")

local function on_device(values, shape)
    return sm.tensor(values, shape, { device = device })
end

local function expect(actual, shape, values, tolerance)
    assert(actual:device() == device, "result moved to a different device")
    check.tensor(device == "cpu" and actual or actual:to("cpu"), shape, values, tolerance)
end

local binary = {
    { "add", function(a, b) return a + b end },
    { "sub", function(a, b) return a - b end },
    { "mul", function(a, b) return a * b end },
    { "div", function(a, b) return a / b end },
    { "pow", function(a, b) return a ^ b end },
    { "maximum", math.max }, { "minimum", math.min },
    { "eq", function(a, b) return a == b and 1 or 0 end },
    { "lt", function(a, b) return a < b and 1 or 0 end },
    { "le", function(a, b) return a <= b and 1 or 0 end },
}
local unary = {
    { "abs", math.abs }, { "neg", function(x) return -x end },
    { "exp", math.exp }, { "log", math.log }, { "sqrt", math.sqrt }, { "tanh", math.tanh },
}

local function run(seed, rounds)
    local draw = random(seed)
    local function integer(low, high) return math.floor(draw() * (high - low + 1)) + low end
    local function tensor(shape)
        local values = {}
        reference.indices(shape, function() values[#values + 1] = integer(1, 16) / 8 end)
        return on_device(values, shape), values
    end
    for case = 1, rounds do
        local ok, problem = pcall(function()
            local rank = integer(1, 5)
            local shape, left_shape, right_shape = {}, {}, {}
            for axis = 1, rank do
                local extent = integer(0, 7)
                shape[axis], left_shape[axis], right_shape[axis] = extent, extent, extent
                if integer(0, 1) == 0 then left_shape[axis] = 1 else right_shape[axis] = 1 end
            end
            local base, base_values = tensor(left_shape)
            local full = base:expand(shape)
            local left = {}
            reference.indices(shape, function(index)
                left[#left + 1] = reference.broadcast_value(base_values, left_shape, index)
            end)
            expect(full, shape, left)
            if rank > 1 and right_shape[1] == 1 then table.remove(right_shape, 1) end
            local right, right_values = tensor(right_shape)
            local copy = on_device(left, shape)
            local sum, maximum = 0, -math.huge
            for _, value in ipairs(left) do
                sum, maximum = sum + value, math.max(maximum, value)
            end
            expect(full:sum(), {}, { sum }, 1e-5)
            if #left > 0 then expect(full:max(), {}, { maximum }) end
            for _, op in ipairs(unary) do
                local expected = {}
                for index, value in ipairs(left) do expected[index] = op[2](value) end
                expect(sm[op[1]](full), shape, expected, 2e-6)
                expect(sm[op[1]](copy), shape, expected, 2e-6)
            end
            for _, op in ipairs(binary) do
                local expected = {}
                reference.indices(shape, function(index)
                    local a = reference.broadcast_value(left, shape, index)
                    local b = reference.broadcast_value(right_values, right_shape, index)
                    expected[#expected + 1] = op[2](a, b)
                end)
                expect(sm[op[1]](full, right), shape, expected, 2e-6)
                expect(sm[op[1]](copy, right), shape, expected, 2e-6)
                if op[1] == "add" then expect(right + full, shape, expected, 2e-6) end
            end
            expect(copy:reshape({ #left }):reshape(shape), shape, left)
            check.tensor(full:to("cpu"), shape, left)
            expect(full:cast("bfloat16"):cast("float32"), shape, left)
            local axes = {}
            for axis = 1, rank do axes[axis] = rank + 1 - axis end
            expect(full:permute(axes):permute(axes), shape, left)
            local selected = {}
            reference.indices(shape, function(index)
                local a = reference.broadcast_value(left, shape, index)
                local b = reference.broadcast_value(right_values, right_shape, index)
                selected[#selected + 1] = a < b and a or b
            end)
            expect(sm.where(full:lt(right), full, right), shape, selected)
            if rank > 1 then expect(full:transpose(1, rank):transpose(1, rank), shape, left) end

            local copies = 1
            for axis, extent in ipairs(left_shape) do
                if extent == 1 then copies = copies * shape[axis] end
            end
            base:requires_grad_()
            local objective = (base + right):sum()
            objective:backward()
            local gradients = {}
            for i = 1, #base_values do gradients[i] = copies end
            expect(base.grad, left_shape, gradients)

            local rows, columns, inner = integer(0, 7), integer(0, 7), integer(0, 7)
            local left_matrix, left_data = tensor({ inner, rows })
            local right_matrix, right_data = tensor({ inner, columns * 2 })
            local a = left_matrix:transpose(1, 2)
            local b = right_matrix:slice(2, 1, columns * 2, 2)
            local product = {}
            for row = 1, rows do
                for column = 1, columns do
                    local total = 0
                    for k = 1, inner do
                        total = total + left_data[(k - 1) * rows + row]
                            * right_data[(k - 1) * 2 * columns + 2 * column - 1]
                    end
                    product[#product + 1] = total
                end
            end
            expect(a:matmul(b), { rows, columns }, product, 2e-6)
            expect(a:to(device):matmul(b:to(device)), { rows, columns }, product, 2e-6)
            local source, vector_data = tensor({ integer(1, 7), 2 })
            local vector = source:select(2, 1)
            local values = {}
            for i = 1, #vector_data, 2 do values[#values + 1] = vector_data[i] end
            local probabilities = reference.softmax(values)
            expect(sm.nn.softmax(vector), { #values }, probabilities, 1e-6)
            expect(sm.nn.softmax(vector + 1000), { #values }, probabilities, 1e-6)
            expect(sm.nn.softmax(vector):sum(), {}, { 1 }, 1e-6)

            local time, channels = integer(0, 7), integer(1, 4)
            local recording, frames = tensor({ 1, channels, time })
            local signal = recording:transpose(2, 3)
            local width, stride, padding = integer(1, 4), integer(1, 3), integer(0, 2)
            local windows = math.max(0, math.floor((time + 2 * padding - width) / stride) + 1)
            local window_shape = { 1, windows, width, channels }
            local samples = {}
            reference.indices(window_shape, function(index)
                local frame = (index[2] - 1) * stride - padding + index[3]
                samples[#samples + 1] = frame >= 1 and frame <= time and frames[(index[4] - 1) * time + frame] or 0
            end)
            expect(signal:unfold1d(width, stride, padding), window_shape, samples)
            expect(signal:to(device):unfold1d(width, stride, padding), window_shape, samples)
        end)
        assert(ok, ("%s fuzz seed %d case %d: %s"):format(device, seed, case, tostring(problem)))
    end
end

local huge, tiny = 1e30, 1e-30
local x = on_device({ huge, tiny, -0.0, math.huge, 0 / 0 })
local log = x:log()
assert(math.abs(log:get(1) - math.log(huge)) < 1e-5)
assert(math.abs(log:get(2) - math.log(tiny)) < 1e-5)
assert(log:get(3) == -math.huge and log:get(4) == math.huge and log:get(5) ~= log:get(5))
assert(1 / x:get(3) == -math.huge and 1 / x:neg():get(3) == math.huge)
expect(sm.nn.softmax(on_device({ 1000, 1000 })), { 2 }, { 0.5, 0.5 })

local count = assert(tonumber(arg[1] or "16"))
local rounds = assert(tonumber(arg[2] or "16"))
local start = assert(tonumber(arg[3] or "9137"))
assert(count >= 1 and count % 1 == 0 and rounds >= 1 and rounds % 1 == 0)
for seed = start, start + count - 1 do run(seed, rounds) end
print(("PASS %s: %d fuzz cases starting at seed %d"):format(device, count * rounds, start))
