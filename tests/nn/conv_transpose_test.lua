-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local function tensor(values, shape)
    return sm.tensor(values, shape, { device = device })
end

local function pattern(count, period)
    local values = {}
    for index = 1, count do values[index] = (index % period - math.floor(period / 2)) / 8 end
    return values
end

local audio = sm.nn.ConvTranspose1d(1, 1, 3, { stride = 2, padding = 1, output_padding = 1, bias = false, device = device })
local samples = tensor({ 1, 4 }, { 1, 2, 1 }):requires_grad_()
sm.no_grad(audio.weight.copy_, audio.weight, tensor({ 1, 2, 3 }, { 1, 3, 1 }))
local upsampled = audio(samples)
check.tensor(upsampled, { 1, 4, 1 }, { 2, 7, 8, 12 })
check.tensor(audio(samples, 3), { 1, 3, 1 }, { 2, 7, 8 })
upsampled:sum():backward()
check.tensor(samples.grad, { 1, 2, 1 }, { 5, 6 })
check.tensor(audio.weight.grad, { 1, 3, 1 }, { 4, 5, 5 })
assert(#audio:parameters() == 1)

local dilated = sm.nn.ConvTranspose1d(1, 1, 2, { dilation = 2, padding = 1, output_padding = 1, bias = false, device = device })
local signal = tensor({ 2, 3 }, { 1, 2, 1 }):requires_grad_()
sm.no_grad(dilated.weight.copy_, dilated.weight, tensor({ 4, 5 }, { 1, 2, 1 }))
local dilation_result = dilated(signal)
check.tensor(dilation_result, { 1, 3, 1 }, { 12, 10, 15 })
dilation_result:sum():backward()
check.tensor(signal.grad, { 1, 2, 1 }, { 5, 9 })
check.tensor(dilated.weight.grad, { 1, 2, 1 }, { 3, 5 })

local input_shape, weight_shape, output_shape = { 2, 2, 3, 4 }, { 4, 2, 2, 3 }, { 2, 3, 4, 6 }
local values, weights, biases, seeds = pattern(48, 11), pattern(48, 7), pattern(6, 5), pattern(144, 13)
local input = tensor(values, input_shape):transpose(2, 3):clone({ memory_format = "contiguous" })
    :transpose(2, 3):requires_grad_()
local weight, bias = tensor(weights, weight_shape), tensor(biases, { 6 })
local grouped = sm.nn.ConvTranspose2d(4, 6, { 2, 2 }, {
    groups = 2, stride = { 2, 1 }, padding = 1, dilation = { 1, 2 }, output_padding = 1, device = device,
})
sm.no_grad(function()
    grouped.weight:copy_(weight)
    grouped.bias:copy_(bias)
end)

local expected, dx, dw, db = {}, {}, {}, {}
for i = 1, #values do dx[i] = 0 end
for i = 1, #weights do dw[i] = 0 end
for c = 1, #biases do db[c] = 0 end
for i = 1, #seeds do
    local c = (i - 1) % 6 + 1
    expected[i], db[c] = biases[c], db[c] + seeds[i]
end
for n = 0, 1 do
    for h = 0, 1 do
        for w = 0, 2 do
            for c = 0, 3 do
                local from = ((n * 2 + h) * 3 + w) * 4 + c + 1
                for ky = 0, 1 do
                    for kx = 0, 1 do
                        local y, x = h * 2 - 1 + ky, w - 1 + kx * 2
                        if y >= 0 and y < 3 and x >= 0 and x < 4 then
                            for channel = 0, 2 do
                                local tap = ((c * 2 + ky) * 2 + kx) * 3 + channel + 1
                                local to = ((n * 3 + y) * 4 + x) * 6 + math.floor(c / 2) * 3 + channel + 1
                                expected[to] = expected[to] + values[from] * weights[tap]
                                dx[from] = dx[from] + seeds[to] * weights[tap]
                                dw[tap] = dw[tap] + seeds[to] * values[from]
                            end
                        end
                    end
                end
            end
        end
    end
end
local result = grouped(input)
check.tensor(result, output_shape, expected, 1e-6)
result:backward(tensor(seeds, output_shape))
check.tensor(input.grad, input_shape, dx, 1e-6)
check.tensor(grouped.weight.grad, weight_shape, dw, 1e-6)
check.tensor(grouped.bias.grad, { 6 }, db, 1e-6)

local compiled = sm.jit(function(x, w, b)
    return grouped.forward(setmetatable({ weight = w, bias = b }, { __index = grouped }), x)
end)
check.tensor(compiled(input, weight, bias), output_shape, expected, 1e-6)
check.tensor(grouped(tensor({}, { 0, 2, 3, 4 })), { 0, 3, 4, 6 }, {})

local depthwise = sm.nn.ConvTranspose2d(2, 2, 2, { stride = 2, groups = 2, device = device })
local masked = depthwise(tensor({ 1, 0 }, { 1, 1, 1, 2 }), { 3, 2 })
assert(masked:shape()[2] == 3)
masked:select(4, 1):sum():backward()
check.tensor(depthwise.weight.grad:select(1, 2), { 2, 2, 1 }, { 0, 0, 0, 0 })
check.fails("smaller than stride or dilation", function() sm.nn.ConvTranspose1d(1, 1, 2, { output_padding = 1 }) end)
check.fails("groups must divide both", function() sm.nn.ConvTranspose2d(2, 3, 2, { groups = 2 }) end)
check.fails("outside the range allowed by stride", function() audio(samples, 5) end)
check.fails("non-empty spatial dimensions", function() audio(tensor({}, { 1, 0, 1 })) end)
check.fails("dimensions must be positive", function()
    local cropped = sm.nn.ConvTranspose1d(1, 1, 1, { padding = 4, device = device })
    cropped(samples)
end)

do
    local bf_layer = sm.nn.ConvTranspose2d(2, 2, 2, { stride = 2, device = device })
    local ref_layer = sm.nn.ConvTranspose2d(2, 2, 2, { stride = 2, device = device })
    sm.no_grad(function()
        local weight = tensor(pattern(16, 7), { 2, 2, 2, 2 })
        bf_layer.weight:copy_(weight)
        ref_layer.weight:copy_(weight)
    end)
    local raw = tensor(pattern(8, 5), { 1, 2, 2, 2 }):cast("bfloat16")
    local bf_input = raw:requires_grad_()
    local bf_output = bf_layer(bf_input)
    assert(bf_output:dtype() == "bfloat16")
    local ref_input = raw:detach():cast("float32"):requires_grad_()
    local ref_output = ref_layer(ref_input):cast("bfloat16")
    assert((bf_output:cast("float32") - ref_output:cast("float32")):abs():max():get() == 0)
    local probe = sm.ones(bf_output:shape(), { device = device })
    local bf_loss = (bf_output:cast("float32") * probe):sum()
    bf_loss:backward()
    local ref_loss = (ref_output:cast("float32") * probe):sum()
    ref_loss:backward()
    assert(bf_input.grad and bf_input.grad:dtype() == "float32" and bf_input.grad:isfinite():all():get())
    assert(bf_layer.weight.grad and bf_layer.weight.grad:dtype() == "float32"
        and bf_layer.bias.grad and bf_layer.bias.grad:dtype() == "float32")
    assert((bf_input.grad - ref_input.grad):abs():max():get() <= 1e-5)
    assert((bf_layer.weight.grad - ref_layer.weight.grad):abs():max():get() <= 1e-5)
end
print("PASS " .. device .. " transposed convolutions, grouped gradients, dilation, output sizing, and JIT")
