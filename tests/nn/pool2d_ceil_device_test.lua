-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    local values = {}
    for index = 1, 25 do values[index] = index end
    local image = sm.tensor(values, { 1, 5, 5, 1 }, { device = device })
    local max_pool = sm.nn.MaxPool2d(2, { stride = 2, ceil_mode = true })
    local avg_pool = sm.nn.AvgPool2d(2, { stride = 2, ceil_mode = true })
    check.tensor(max_pool(image):to("cpu"), { 1, 3, 3, 1 },
        { 7, 9, 10, 17, 19, 20, 22, 24, 25 }, 0)
    check.tensor(avg_pool(image):to("cpu"), { 1, 3, 3, 1 },
        { 4, 6, 7.5, 14, 16, 17.5, 21.5, 23.5, 25 }, 1e-5)
    local grad = sm.grad(function(value) return avg_pool(value):sum() end)(image)
    local g = grad:to("cpu"):reshape({ 5, 5 })
    assert(math.abs(g:get(1, 1) - 0.25) < 1e-5 and math.abs(g:get(1, 5) - 0.5) < 1e-5
        and math.abs(g:get(5, 5) - 1) < 1e-5)
    local padded = sm.nn.AvgPool2d(2, { stride = 2, padding = 1, ceil_mode = true })
    assert(padded(image):shape()[2] == 3 and padded(image):shape()[3] == 3)
    local bf = max_pool(image:cast("bfloat16"))
    assert(bf:dtype() == "bfloat16")
    check.tensor(bf:to("cpu"):cast("float32"), { 1, 3, 3, 1 },
        { 7, 9, 10, 17, 19, 20, 22, 24, 25 }, 0)
    print("PASS " .. device .. " pool2d ceil forward, padding, gradients, and BF16 parity")
end
