-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }
local function tensor(values, shape)
    return sm.tensor(values, shape, options)
end

local negative, positive = -30, 30
local tail = math.exp(negative)
local values = { -math.huge, negative, 0, positive, math.huge }
local cases = {
    { "sigmoid", { 0, tail, 0.5, 1, 1 }, { 0, tail, 0.25, tail, 0 } },
    { "softplus", { 0, tail, math.log(2), positive, math.huge }, { 0, tail, 0.5, 1, 1 } },
}

for _, case in ipairs(cases) do
    local name, expected, derivatives = unpack(case)
    local operation = sm[name]
    local input = tensor(values):requires_grad_()
    local result = operation(input)
    check.tensor(result, { 5 }, expected, 1e-7)
    assert(math.abs(result:get(2) / tail - 1) < 2e-6, name .. " lost its negative tail")
    result:sum():backward()
    check.tensor(input.grad, { 5 }, derivatives, 1e-7)
    for index, derivative in ipairs(derivatives) do
        if derivative == tail then
            assert(math.abs(input.grad:get(index) / tail - 1) < 2e-6, name .. " lost its gradient tail")
        end
    end
    local copied = tensor(values)
    assert(copied[name .. "_"](copied) == copied and copied:version() == 1)
    check.tensor(copied, { 5 }, expected, 1e-7)
    assert(operation(tensor({ 0 / 0 })):isnan():all():get())
    check.tensor(operation(tensor({}, { 2, 0 })), { 2, 0 }, {})
    check.gradient(operation, { tensor({ -2.5, -0.75, 0, 0.2, 3 }) })

    local view = tensor({ -2, 0, 1, 3 }, { 2, 2 }):transpose(1, 2)
    local compiled = sm.jit(function(value) return operation(value + 1) * 2 end)
    check.tensor(compiled(view), { 2, 2 }, (operation(view + 1) * 2):to_table({ flat = true }), 1e-6)
end

print("PASS " .. device .. " stable sigmoid and softplus, extreme values, gradients, in-place variants, and JIT")
