-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local weight = sm.ones({ 1, 1, 2, 2, 1 }, { requires_grad = true })
local layer = sm.nn.ConvTranspose3d(1, 1, { 1, 2, 2 }, { weight = weight, bias = false })
local input = sm.ones({ 1, 1, 2, 2, 1 })
local output = layer(input)
assert(output:shape()[1] == 1 and output:shape()[2] == 1 and output:shape()[3] == 3
    and output:shape()[4] == 3 and output:shape()[5] == 1)
check.tensor(output, { 1, 1, 3, 3, 1 }, { 1, 2, 1, 2, 4, 2, 1, 2, 1 }, 0)
local functional = sm.nn.conv_transpose3d(input, weight, nil, {})
check.tensor(functional, { 1, 1, 3, 3, 1 }, { 1, 2, 1, 2, 4, 2, 1, 2, 1 }, 0)
local requested = layer(input, { 1, 3, 3 })
assert(requested:shape()[3] == 3 and requested:shape()[4] == 3)
local strided = sm.nn.ConvTranspose3d(1, 1, { 1, 2, 2 }, { weight = weight, bias = false,
    stride = { 1, 2, 2 } })
local strided_output = strided(input)
assert(strided_output:shape()[3] == 4 and strided_output:shape()[4] == 4)
local bias_layer = sm.nn.ConvTranspose3d(1, 1, { 1, 1, 1 }, { bias = true, seed = 7 })
assert(bias_layer(input):shape()[2] == 1 and bias_layer(input):shape()[3] == 2 and bias_layer(input):shape()[4] == 2)
local grad = sm.grad(function(w)
    return sm.sum(sm.nn.conv_transpose3d(input, w, nil, {}))
end)(weight)
assert(grad:shape()[1] == 1 and grad:shape()[2] == 1 and grad:shape()[3] == 2
    and grad:shape()[4] == 2 and grad:shape()[5] == 1)
check.fails("unknown ConvTranspose3d option", function()
    sm.nn.ConvTranspose3d(1, 1, 1, { bogus = 1 })
end)
check.fails("invalid ConvTranspose3d output size", function()
    layer(input, { 2, 2 })
end)
print("PASS ConvTranspose3d module/functional, output size, stride, bias, gradients, and validation")
