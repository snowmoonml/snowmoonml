-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

return function(device)
    local function tensor(values, shape, format)
        return sm.tensor(values, shape, { device = device, dtype = format })
    end
    local function close(value, shape, expected, tolerance)
        check.tensor(value:to("cpu"), shape, expected, tolerance or 2e-6)
    end

    local layer = sm.nn.BatchNorm(2, { device = device, epsilon = 1, momentum = 0.25 })
    local shape = { 2, 2 }
    local x = tensor({ 1, 2, 3, 6 }, shape):requires_grad_()
    check.fails("BatchNorm needs a training mode", function() layer(x) end)
    local output = layer:call({ training = true }, x)
    local a, b = math.sqrt(2), math.sqrt(5)
    close(output, shape, { -1 / a, -2 / b, 1 / a, 2 / b })
    close(layer.running_mean, { 2 }, { 0.5, 1 })
    close(layer.running_var, { 2 }, { 1.25, 2.75 })
    local loss = (output * tensor({ 1, 2, 3, 5 }, shape)):sum()
    loss:backward()
    close(x.grad, shape, { -1 / (2 * a), -3 / (10 * b), 1 / (2 * a), 3 / (10 * b) })
    close(layer.weight.grad, { 2 }, { 2 / a, 6 / b })
    close(layer.bias.grad, { 2 }, { 4, 7 })
    close(layer.running_mean, { 2 }, { 0.5, 1 })
    close(layer.running_var, { 2 }, { 1.25, 2.75 })

    local restored = sm.nn.BatchNorm(2, { device = device, epsilon = 1, momentum = 0.25 })
    restored:load_state_dict(layer:state_dict()):eval()
    assert(#restored:parameters() == 2)
    local model = sm.nn.Module(function(self, value) return self.norm(value) end)
        :register_module("norm", layer):train()
    local row = tensor({ 3, 6 }, { 1, 2 }):requires_grad_()
    local expected = { 2.5 / math.sqrt(2.25), 5 / math.sqrt(3.75) }
    close(restored(row), { 1, 2 }, expected)
    local evaluation = model:call({ training = false }, row)
    close(evaluation, { 1, 2 }, expected)
    evaluation:sum():backward()
    close(row.grad, { 1, 2 }, { 1 / math.sqrt(2.25), 1 / math.sqrt(3.75) })
    close(layer.running_mean, { 2 }, { 0.5, 1 })
    check.fails("more than one value per channel", function() model(row) end)
    sm.no_grad(function() model(x) end)
    close(layer.running_mean, { 2 }, { 0.875, 1.75 })
    close(layer.running_var, { 2 }, { 1.4375, 4.0625 })

    local plain = sm.nn.BatchNorm(2, { device = device, affine = false, momentum = 0 }):train()
    assert(#plain:parameters() == 0)
    local image_shape = { 1, 2, 3, 2 }
    local image = tensor({ 1, 2, -1, 4, 1, 4, -2, -1, 3, 0, 2, 0 }, image_shape):transpose(2, 3)
    local image_output = plain(image)
    local comparison = plain(image:clone({ memory_format = "contiguous" }))
    close((image_output - comparison):abs():max(), {}, { 0 })
    close(plain.running_var, { 2 }, { 1, 1 })
    close(plain.running_mean, { 2 }, { 0, 0 })

    local bf = sm.nn.BatchNorm(2, { device = device, affine = false }):train()
    local fp = sm.nn.BatchNorm(2, { device = device, affine = false }):train()
    local bf_image = image:cast("bfloat16"):transpose(2, 3):requires_grad_()
    local bf_output = bf(bf_image)
    assert(bf_output:dtype() == "bfloat16" and bf.running_var:dtype() == "float32")
    local expected_bf = fp(bf_image:detach():cast("float32")):cast("bfloat16"):cast("float32")
    close((bf_output:cast("float32") - expected_bf):abs():max(), {}, { 0 })
    close((bf.running_var - fp.running_var):abs():max(), {}, { 0 })
    bf_output:cast("float32"):sum():backward()
    assert(bf_image.grad:dtype() == "float32")

    local empty = sm.zeros({ 0, 2 }, { device = device })
    check.fails("more than one value per channel", function() plain(empty) end)
    close(plain:eval()(empty), { 0, 2 }, {})
    check.fails("channels on the last axis", function() layer(tensor({ 1, 2 }, { 1, 1, 2 }):reshape({ 2 })) end)
    check.fails("float32 or bfloat16", function() layer(sm.indices({ 1, 2 }, { 1, 2 }, { device = device })) end)
    check.fails("BatchNorm options must be a table", function() sm.nn.BatchNorm(2, false) end)
    check.fails("momentum must be between", function() sm.nn.BatchNorm(2, { momentum = -1 }) end)
    check.fails("epsilon must be positive", function() sm.nn.BatchNorm(2, { epsilon = 1e-60 }) end)
    do
        local function make()
            local norm = sm.nn.BatchNorm(2, { device = device, epsilon = 1, momentum = 0.25 }):train()
            sm.no_grad(function()
                norm.weight:set_(1.3, 1):set_(0.7, 2)
                norm.bias:set_(0.2, 1):set_(-0.4, 2)
                norm.running_mean:set_(0.1, 1):set_(-0.2, 2)
                norm.running_var:set_(1.1, 1):set_(0.9, 2)
            end)
            return norm
        end
        local point = tensor({ 1, 2, 3, 6 }, { 2, 2 })
        local direction = tensor({ 0.2, -0.1, 0.4, 0.3 }, { 2, 2 })
        local active, reference = make(), make()
        local value, tangent = sm.jvp(function(v) return active(v) end, { point }, { direction })
        local plain = reference(point)
        local tolerance = device == "cuda" and 1e-4 or 1e-5
        close((value - plain):abs():max(), {}, { 0 }, tolerance)
        close((active.running_mean - reference.running_mean):abs():max(), {}, { 0 }, tolerance)
        close((active.running_var - reference.running_var):abs():max(), {}, { 0 }, tolerance)
        local step = 1e-2
        local left, right = make(), make()
        local numeric = (left(point + step * direction) - right(point - step * direction)) / (2 * step)
        close((tangent - numeric):abs():max(), {}, { 0 }, 2e-2)

        local function objective(x)
            local y = active(x)
            return (y * y * y):sum()
        end
        local first = sm.grad(objective)
        local reverse = sm.grad(function(x)
            return (first(x) * direction):sum()
        end)(point)
        local _, mixed = sm.jvp(first, { point }, { direction })
        assert((reverse - mixed):abs():max():get() <= tolerance,
            "BatchNorm training jvp(grad) differs from grad(grad)")
        local numeric_second = (first(point + step * direction) - first(point - step * direction)) / (2 * step)
        assert((reverse - numeric_second):abs():max():get() <= 2e-2,
            "BatchNorm training higher-order derivative differs from finite difference")
    end

    local compiled = sm.jit(function(value) return layer(value) end)
    check.fails("unavailable inside sm.jit", function() compiled(x) end)
    local remat = sm.remat(function(value) return layer(value) end)
    check.fails("unavailable in a remat region", function() remat(x) end)
    close(layer.running_mean, { 2 }, { 0.875, 1.75 })

    print("PASS " .. device .. " BatchNorm statistics, gradients, forward modes, and state restore")
end
