-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    local function sample(count, scale)
        local values = {}
        for i = 1, count do values[i] = ((i * 11) % 17 - 8) * scale end
        return values
    end

    local values = sample(2 * 4 * 5 * 2, 1 / 8)
    local weights, biases = sample(2 * 2 * 3 * 2, 1 / 16), { -0.25, 0.125 }
    local input = sm.tensor(values, { 2, 5, 4, 2 }, { device = device }):transpose(2, 3)
    local weight = sm.tensor(weights, { 2, 2, 3, 2 }, { device = device })
    local bias = sm.tensor(biases, { 2 }, { device = device })
    local layer = sm.nn.Conv2d(2, 2, { 2, 3 }, { stride = { 1, 2 }, padding = { 1, 0 }, seed = 11, device = device })
    sm.no_grad(function()
        layer.weight:copy_(weight)
        layer.bias:copy_(bias)
    end)

    local expected, input_gradient = {}, {}
    for i = 1, #values do input_gradient[i] = 0 end
    for batch = 1, 2 do
        for y = 1, 5 do
            for x = 1, 2 do
                for out = 1, 2 do
                    local result = biases[out]
                    for ky = 1, 2 do
                        local row = y + ky - 2
                        if row >= 1 and row <= 4 then
                            for kx = 1, 3 do
                                local col = 2 * (x - 1) + kx
                                for channel = 1, 2 do
                                    local from = (((batch - 1) * 5 + col - 1) * 4 + row - 1) * 2 + channel
                                    local tap = (((out - 1) * 2 + ky - 1) * 3 + kx - 1) * 2 + channel
                                    result = result + values[from] * weights[tap]
                                    input_gradient[from] = input_gradient[from] + weights[tap]
                                end
                            end
                        end
                    end
                    expected[#expected + 1] = result
                end
            end
        end
    end

    local tracked = sm.tensor(values, { 2, 5, 4, 2 }, { device = device, requires_grad = true })
    local output = layer(tracked:transpose(2, 3))
    check.tensor(output:to("cpu"), { 2, 5, 2, 2 }, expected, 1e-6)
    output:sum():backward()
    check.tensor(tracked.grad:to("cpu"), { 2, 5, 4, 2 }, input_gradient, 1e-6)
    check.tensor(layer.bias.grad:to("cpu"), { 2 }, { 20, 20 })

    local small = input:slice(1, 1, 1):slice(2, 1, 2)
    check.gradient(function(x, w, b)
        return layer.forward(setmetatable({ weight = w, bias = b }, { __index = layer }), x)
    end, { small, weight, bias })

    local bare = sm.nn.Conv2d(1, 1, 2, { bias = false, device = device })
    assert(bare.bias == nil and #bare:parameters() == 1)
    local hand = sm.tensor({ 1, 2, 3, 4 }, { 1, 2, 2, 1 }, { device = device })
    sm.no_grad(bare.weight.copy_, bare.weight, hand)
    check.tensor(bare(hand), { 1, 1, 1, 1 }, { 30 })
    check.tensor(bare(hand:slice(2, 1, 1)), { 1, 0, 1, 1 }, {})
    local compiled = sm.jit(function(x, w)
        return bare.forward(setmetatable({ weight = w }, { __index = bare }), x)
    end)
    check.tensor(compiled(hand, bare.weight), { 1, 1, 1, 1 }, { 30 })
    check.fails("invalid Conv2d stride", function() sm.nn.Conv2d(1, 1, 2, { stride = { 1, 0 } }) end)
    check.fails("invalid Conv2d padding", function() sm.nn.Conv2d(1, 1, 2, { padding = -1 }) end)
    check.fails("groups must divide both", function() sm.nn.Conv2d(4, 3, 2, { groups = 2 }) end)
    check.fails("groups must divide both", function() sm.nn.Conv2d(3, 4, 2, { groups = 2 }) end)
    check.fails("groups must be a positive integer", function() sm.nn.Conv2d(2, 2, 2, { groups = 0 }) end)
    check.fails("invalid Conv2d dilation", function() sm.nn.Conv2d(1, 1, 2, { dilation = { 2, 0 } }) end)
    check.fails("Conv2d expects", function() bare(weight) end)

    do
        local depth = sm.nn.Conv2d(2, 2, 3, { groups = 2, padding = 1, bias = false, seed = 19, device = device })
        local base = sm.tensor(sample(1 * 2 * 3 * 2, 1 / 8), { 1, 2, 3, 2 }, { device = device })
        local direction = sm.tensor(sample(1 * 2 * 3 * 2, 1 / 16), { 1, 2, 3, 2 }, { device = device })
        local function objective(x)
            return depth(x):sum()
        end
        local value, tangent = sm.jvp(objective, { base }, { direction })
        local step = 1e-3
        local high = objective(base + step * direction)
        local low = objective(base - step * direction)
        assert(math.abs(tangent:get() - (high:get() - low:get()) / (2 * step)) <= 2e-4,
            "depthwise Conv2d JVP mismatch")
        check.tensor(value, {}, { objective(base):get() })
    end

    local pointwise = sm.nn.Conv2d(2, 2, 1, { bias = false, device = device })
    local matrix = sm.tensor({ 2, 3, -1, 4 }, { 2, 1, 1, 2 }, { device = device })
    sm.no_grad(pointwise.weight.copy_, pointwise.weight, matrix)
    local source = sm.tensor({ 99, 99, 1, 2, 3, 4, 5, 6 }, { 2, 1, 2, 2 },
        { device = device, requires_grad = true })
    local offset_view = source:reshape({ 1, 1, 4, 2 }):slice(3, 2, 4)
    local point_output, allocations = check.allocations(pointwise, offset_view)
    assert(allocations == 1, "pointwise convolution should allocate only its matmul output")
    check.tensor(point_output:to("cpu"), { 1, 1, 3, 2 }, { 8, 7, 18, 13, 28, 19 })
    point_output:sum():backward(nil, { retain_graph = true })
    check.tensor(source.grad:to("cpu"), { 2, 1, 2, 2 }, { 0, 0, 1, 7, 1, 7, 1, 7 })
    check.tensor(pointwise.weight.grad:to("cpu"), { 2, 1, 1, 2 }, { 9, 12, 9, 12 })
    sm.no_grad(source.set_, source, 9, 1, 1, 2, 1)
    check.fails("modified in place", function() point_output:sum():backward() end)

    local point_strided = input:slice(1, 1, 1)
    local packed = point_strided:to(device)
    local slow = pointwise(point_strided):to("cpu")
    local fast = pointwise(packed):to("cpu")
    assert((slow - fast):abs():max():get() == 0, "strided pointwise fallback changed values")

    local options = { device = device }
    local grouped = sm.nn.Conv2d(4, 4, 1, { groups = 2, bias = false, device = device })
    local group_weights = sm.tensor({ 1, 10, 2, 20, 3, 30, 4, 40 }, { 4, 1, 1, 2 }, options)
    sm.no_grad(grouped.weight.copy_, grouped.weight, group_weights)
    local pixels = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 1, 2, 4 }, options):requires_grad_()
    local result = grouped(pixels)
    check.tensor(result:to("cpu"), { 1, 1, 2, 4 }, { 21, 42, 129, 172, 65, 130, 261, 348 })
    result:select(4, 1):sum():backward()
    check.tensor(pixels.grad:to("cpu"), { 1, 1, 2, 4 }, { 1, 10, 0, 0, 1, 10, 0, 0 })
    check.tensor(grouped.weight.grad:to("cpu"), { 4, 1, 1, 2 }, { 6, 8, 0, 0, 0, 0, 0, 0 })

    local depthwise = sm.nn.Conv2d(2, 4, { 2, 3 }, { groups = 2, padding = { 1, 0 }, seed = 9, device = device })
    local depth_weights = sm.no_grad(depthwise.weight.to, depthwise.weight, device)
    local depth_bias = sm.no_grad(depthwise.bias.to, depthwise.bias, device)
    local strided = input:slice(1, 1, 1):slice(2, 1, 2)
    check.gradient(function(x, w, b)
        return depthwise.forward(setmetatable({ weight = w, bias = b }, { __index = depthwise }), x)
    end, { strided, depth_weights, depth_bias })

    local dilated = sm.nn.Conv2d(1, 1, 2, { dilation = { 2, 1 }, bias = false, device = device })
    sm.no_grad(dilated.weight.copy_, dilated.weight, sm.ones({ 1, 2, 2, 1 }, options))
    local plane = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, { 1, 3, 3, 1 }, options):requires_grad_()
    local dilated_output = dilated(plane)
    check.tensor(dilated_output:to("cpu"), { 1, 1, 2, 1 }, { 18, 22 })
    dilated_output:sum():backward()
    check.tensor(plane.grad:to("cpu"), { 1, 3, 3, 1 }, { 1, 2, 1, 0, 0, 0, 1, 2, 1 })
    check.tensor(dilated.weight.grad:to("cpu"), { 1, 2, 2, 1 }, { 3, 5, 15, 17 })
    local dilated_grouped = sm.nn.Conv2d(2, 4, 2, { groups = 2, dilation = 2, padding = 1, seed = 3, device = device })
    check.gradient(dilated_grouped, { strided })

    if device == "cuda" then
        local dispatch = require("snowmoon.ops.primitives.depthwise2d")
        local direct = sm.nn.Conv2d(5, 5, 3, { groups = 5, padding = 1, seed = 9, device = device })
        local storage = sm.tensor(sample(3 * 5 * 7 * 5, 1 / 8), { 3, 5, 7, 5 }, options):requires_grad_()
        local upstream = sm.tensor(sample(2 * 5 * 7 * 5, 1 / 16), { 2, 7, 5, 5 }, options):transpose(2, 3)
        assert(dispatch.eligible(storage:slice(1, 2, 3), direct.weight))
        local function evaluate()
            storage:zero_grad()
            direct.weight:zero_grad()
            local output = direct(storage:slice(1, 2, 3))
            output:backward(upstream)
            return output, storage.grad, direct.weight.grad
        end
        local output, dx, dw = evaluate()
        local eligible = dispatch.eligible
        dispatch.eligible = function() return false end
        local ok, expected, input_gradient, weight_gradient = pcall(evaluate)
        dispatch.eligible = eligible
        assert(ok, expected)
        assert((output - expected):abs():max():get() <= 2e-6, "direct depthwise output mismatch")
        assert((dx - input_gradient):abs():max():get() <= 2e-6, "direct depthwise input gradient mismatch")
        assert((dw - weight_gradient):abs():max():get() <= 2e-6, "direct depthwise weight gradient mismatch")

        direct.weight:zero_grad()
        local empty = direct(sm.tensor({}, { 0, 2, 3, 5 }, options))
        check.tensor(empty:to("cpu"), { 0, 2, 3, 5 }, {})
        empty:sum():backward()
        assert(direct.weight.grad:abs():max():get() == 0, "empty depthwise batch must give a zero weight gradient")
        print("PASS direct CUDA depthwise output and gradients against grouped convolution")
    end
    do
        local bf_layer = sm.nn.Conv2d(2, 2, { 2, 3 }, { stride = { 1, 2 }, padding = { 1, 0 }, seed = 11, device = device })
        local ref_layer = sm.nn.Conv2d(2, 2, { 2, 3 }, { stride = { 1, 2 }, padding = { 1, 0 }, seed = 11, device = device })
        bf_layer:load_state_dict({ weight = weight, bias = bias })
        ref_layer:load_state_dict({ weight = weight, bias = bias })
        local raw = sm.tensor(values, { 2, 5, 4, 2 }, { device = device }):transpose(2, 3):cast("bfloat16")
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
        assert((bf_layer.bias.grad - ref_layer.bias.grad):abs():max():get() <= 1e-5)
    end
    do
        local bf_weight = sm.nn.Conv2d(2, 2, { 2, 3 }, { stride = { 1, 2 }, padding = { 1, 0 },
            seed = 11, device = device, dtype = "bfloat16" })
        assert(bf_weight.weight:dtype() == "bfloat16" and bf_weight.bias:dtype() == "bfloat16")
        local ref_weight = sm.nn.Conv2d(2, 2, { 2, 3 }, { stride = { 1, 2 }, padding = { 1, 0 },
            seed = 11, device = device })
        sm.no_grad(function()
            ref_weight.weight:copy_(bf_weight.weight:cast("float32"))
            ref_weight.bias:copy_(bf_weight.bias:cast("float32"))
        end)
        local raw_input = sm.tensor(values, { 2, 5, 4, 2 }, { device = device })
        local f32_output = bf_weight(raw_input)
        assert(f32_output:dtype() == "float32")
        assert((f32_output - ref_weight(raw_input)):abs():max():get() <= 1e-6)
        local bf_input = raw_input:cast("bfloat16"):requires_grad_()
        local bf_output = bf_weight(bf_input)
        assert(bf_output:dtype() == "bfloat16")
        local ref_input = raw_input:cast("bfloat16"):cast("float32"):requires_grad_()
        local ref_output = ref_weight(ref_input):cast("bfloat16")
        assert((bf_output:cast("float32") - ref_output:cast("float32")):abs():max():get() <= 1e-5)
        bf_output:cast("float32"):sum():backward()
        ref_output:cast("float32"):sum():backward()
        assert(bf_input.grad and bf_input.grad:dtype() == "float32")
        assert(bf_weight.weight.grad and bf_weight.weight.grad:dtype() == "float32")
        assert(bf_weight.bias.grad and bf_weight.bias.grad:dtype() == "float32")
        assert((bf_input.grad - ref_input.grad):abs():max():get() <= 1e-5)
        check.fails("dtype must be float32 or bfloat16", function()
            sm.nn.Conv2d(2, 2, 1, { device = device, dtype = "float64" })
        end)
    end
    print("PASS " .. device .. " Conv2d forward, strided input, padding, grouped isolation, and numerical gradients")
end
