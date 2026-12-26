-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local device = arg[1] or "cpu"
local function tensor(values, shape)
    return sm.tensor(values, shape, { device = device })
end

local function close(actual, shape, expected, tolerance)
    check.tensor(actual:to("cpu"), shape, expected, tolerance or 3e-6)
end

local batches, spatial, channels = 2, 6, 4
local shape = { batches, 2, 3, channels }
local epsilon = 0.03125
local values, upstream = {}, {}
local scales, offsets = { 0.5, 1.5, 0.75, -0.5 }, { 0.25, -0.25, 0.5, 1 }
for i = 1, batches * spatial * channels do
    values[i] = (i * 13 % 31 - 16) / 4
    upstream[i] = (i * 11 % 17 - 8) / 8
end

-- Independent scalar FP64 reductions and analytic backward by sample and group.
local function reference(groups)
    local result, dx, dw, db = {}, {}, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }
    local per_group = channels / groups
    local count = spatial * per_group
    for n = 0, batches - 1 do
        for group = 0, groups - 1 do
            local first = group * per_group + 1
            local indices, channel_ids = {}, {}
            for position = 0, spatial - 1 do
                for channel = first, first + per_group - 1 do
                    indices[#indices + 1] = (n * spatial + position) * channels + channel
                    channel_ids[#channel_ids + 1] = channel
                end
            end
            local sum = 0
            for _, index in ipairs(indices) do sum = sum + values[index] end
            local mean = sum / count
            local squares = 0
            for _, index in ipairs(indices) do squares = squares + (values[index] - mean)^2 end
            local inv = 1 / math.sqrt(squares / count + epsilon)
            local gradients, normalized = {}, {}
            local gradient_sum, projected_sum = 0, 0
            for slot, index in ipairs(indices) do
                local channel = channel_ids[slot]
                local unit = (values[index] - mean) * inv
                local gradient = upstream[index] * scales[channel]
                normalized[slot], gradients[slot] = unit, gradient
                result[index] = unit * scales[channel] + offsets[channel]
                dw[channel] = dw[channel] + upstream[index] * unit
                db[channel] = db[channel] + upstream[index]
                gradient_sum = gradient_sum + gradient
                projected_sum = projected_sum + gradient * unit
            end
            for slot, index in ipairs(indices) do
                dx[index] = inv * (gradients[slot] - (gradient_sum + normalized[slot] * projected_sum) / count)
            end
        end
    end
    return result, dx, dw, db
end

local input, probe = tensor(values, shape), tensor(upstream, shape)
local weight, bias = tensor(scales), tensor(offsets)
for _, groups in ipairs({ 1, 2, channels }) do
    local expected, expected_dx, expected_dw, expected_db = reference(groups)
    local apply = groups == channels and sm.nn.instance_norm or sm.nn.group_norm
    local function normalize(x, w, b, axis)
        return apply(x, { groups = groups < channels and groups or nil, epsilon = epsilon, axis = axis,
            weight = w, bias = b })
    end
    close(normalize(input, weight, bias), shape, expected)
    local dx, dw, db = sm.grad(function(x, w, b)
        return (normalize(x, w, b) * probe):sum()
    end)(input, weight, bias)
    close(dx, shape, expected_dx)
    close(dw, { channels }, expected_dw)
    close(db, { channels }, expected_db)
    close(normalize(input:permute({1, 4, 2, 3}), weight, bias, 2):permute({1, 3, 4, 2}), shape, expected)
    close(normalize(input:permute({1, 2, 4, 3}), weight, bias, 3):permute({1, 2, 4, 3}), shape, expected)
    local channels_first = input:permute({1, 4, 2, 3}):contiguous()
    close(normalize(channels_first, weight, bias, 2):permute({1, 3, 4, 2}), shape, expected)
    local probe_first = probe:permute({1, 4, 2, 3}):contiguous()
    local dx_first, dw_first, db_first = sm.grad(function(x, w, b)
        return (normalize(x, w, b, 2) * probe_first):sum()
    end)(channels_first, weight, bias)
    close(dx_first:permute({1, 3, 4, 2}), shape, expected_dx)
    close(dw_first, { channels }, expected_dw)
    close(db_first, { channels }, expected_db)
    do
        local ones = tensor({ 1, 1, 1, 1 }, { channels })
        local zeros = tensor({ 0, 0, 0, 0 }, { channels })
        local function plain_norm(x, axis)
            return sm.nn.group_norm(x, { groups = groups, epsilon = epsilon, axis = axis })
        end
        local function affine_norm(x, axis)
            return sm.nn.group_norm(x, { groups = groups, epsilon = epsilon, axis = axis,
                weight = ones, bias = zeros })
        end
        close(plain_norm(input), shape, affine_norm(input):to_table({ flat = true }))
        local plain_dx = sm.grad(function(x) return (plain_norm(x) * probe):sum() end)(input)
        local affine_dx = sm.grad(function(x) return (affine_norm(x) * probe):sum() end)(input)
        close(plain_dx, shape, affine_dx:to_table({ flat = true }))
        local first_axis = input:permute({ 1, 4, 2, 3 }):contiguous()
        local plain_first = plain_norm(first_axis, 2)
        local affine_first = affine_norm(first_axis, 2)
        close(plain_first, { batches, channels, 2, 3 }, affine_first:to_table({ flat = true }))
    end
    local compiled = sm.jit(function(x, w, b) return normalize(x, w, b) end)
    close(compiled(input, weight, bias), shape, expected)
    local bf = input:cast("bfloat16")
    local bf_output = normalize(bf, weight, bias)
    assert(bf_output:dtype() == "bfloat16")
    close(bf_output, shape, normalize(bf:cast("float32"), weight, bias):cast("bfloat16"):to_table({ flat = true }), 0)
    local bf_grad_input = input:cast("bfloat16"):requires_grad_()
    normalize(bf_grad_input, weight, bias):cast("float32"):sum():backward()
    assert(bf_grad_input.grad and bf_grad_input.grad:dtype() == "float32"
        and bf_grad_input.grad:isfinite():all():get())
end

local plain = sm.nn.InstanceNorm(channels, { device = device })
assert(#plain:parameters() == 0 and next(plain:state_dict()) == nil)
local grouped = sm.nn.GroupNorm(channels, { groups = channels, affine = false, device = device })
close((plain(input) - grouped(input)):abs():max(), {}, { 0 }, 0)
close((plain:train()(input) - plain:eval()(input)):abs():max(), {}, { 0 }, 0)

local layer = sm.nn.GroupNorm(channels, { groups = 2, device = device, epsilon = epsilon })
assert(#layer:parameters() == 2 and layer.running_mean == nil and layer.running_var == nil)
layer:load_state_dict({ weight = weight, bias = bias })
local group_expected = reference(2)
close(layer(input), shape, group_expected)
local parameter = weight:clone():requires_grad_()
local instance = sm.nn.InstanceNorm(channels, { affine = true, weight = parameter, bias = false, epsilon = epsilon })
assert(#instance:parameters() == 1 and instance.weight == parameter)
close((instance(input) - sm.nn.instance_norm(input, { weight = weight, epsilon = epsilon })):abs():max(), {}, { 0 }, 0)

local singleton = tensor({ 3, 5 }, { 1, 2 }):requires_grad_()
local singleton_output = sm.nn.group_norm(singleton, { groups = 2 })
close(singleton_output, { 1, 2 }, { 0, 0 }, 0)
singleton_output:sum():backward()
close(singleton.grad, { 1, 2 }, { 0, 0 }, 0)
local empty = tensor({}, { 0, 3, channels }):requires_grad_()
local empty_output = layer(empty)
close(empty_output, { 0, 3, channels }, {})
empty_output:sum():backward()
close(empty.grad, { 0, 3, channels }, {})

check.fails("groups must be a positive integer", function() sm.nn.GroupNorm(channels) end)
check.fails("groups must divide", function() sm.nn.GroupNorm(channels, { groups = 3 }) end)
check.fails("axis must be a one-based non-batch axis", function() sm.nn.group_norm(input, { groups = 2, axis = 1 }) end)
check.fails("requires more than one spatial value", function() sm.nn.instance_norm(singleton:reshape({ 1, 1, 2 })) end)
check.fails("unknown InstanceNorm option", function() sm.nn.InstanceNorm(channels, { track_running_stats = true }) end)
check.fails("per-channel", function() sm.nn.group_norm(input, { groups = 2, weight = tensor({ 1 }) }) end)
check.fails("positive and finite", function() sm.nn.group_norm(input, { groups = 2, epsilon = 1e-100 }) end)

do
    local generator = sm.random.generator(37)
    local x = sm.randn({ 2, 2, 3, 4 }, generator, { device = device })
    local direction = sm.randn({ 2, 2, 3, 4 }, generator, { device = device })
    local w = sm.randn({ 4 }, generator, { device = device })
    local b = sm.randn({ 4 }, generator, { device = device })
    local weights = sm.randn({ 2, 2, 3, 4 }, generator, { device = device })
    local function output(value)
        return sm.nn.group_norm(value, { groups = 2, weight = w, bias = b, epsilon = 1e-3 })
    end
    local function loss(value) return (output(value) * weights):sum() end
    local _, tangent = sm.jvp(loss, { x }, { direction })
    local eps = 1e-3
    local plus = sm.no_grad(function() return loss(x + direction * eps):get() end)
    local minus = sm.no_grad(function() return loss(x - direction * eps):get() end)
    local numeric = (plus - minus) / (2 * eps)
    assert(math.abs(tangent:get() - numeric) <= 2e-3 * math.max(1, math.abs(numeric)))
    local first = sm.grad(loss)
    local reverse = sm.grad(function(value)
        return (first(value) * direction):sum()
    end)(x)
    local _, mixed = sm.jvp(first, { x }, { direction })
    local tolerance = device == "cuda" and 1e-4 or 1e-5
    assert((reverse - mixed):abs():max():get() <= tolerance)
end
do
    local options64 = { device = device, dtype = "float64" }
    local input64 = sm.tensor(values, shape, options64)
    local weight64 = sm.tensor(scales, { channels }, options64)
    local bias64 = sm.tensor(offsets, { channels }, options64)
    local probe64 = sm.tensor(upstream, shape, options64)
    local expected, expected_dx, expected_dw, expected_db = reference(2)
    local grouped64 = sm.nn.GroupNorm(channels, { groups = 2, device = device, dtype = "float64", epsilon = epsilon })
    assert(grouped64.weight:dtype() == "float64" and grouped64.bias:dtype() == "float64")
    grouped64:load_state_dict({ weight = weight64, bias = bias64 })
    local output64 = grouped64(input64)
    assert(output64:dtype() == "float64")
    close(output64, shape, expected, 1e-12)
    local dx64, dw64, db64 = sm.grad(function(x, w, b)
        return (sm.nn.group_norm(x, { groups = 2, weight = w, bias = b, epsilon = epsilon }) * probe64):sum()
    end)(input64, weight64, bias64)
    close(dx64, shape, expected_dx, 1e-12)
    close(dw64, { channels }, expected_dw, 1e-12)
    close(db64, { channels }, expected_db, 1e-12)
    local instance64 = sm.nn.InstanceNorm(channels, { device = device, dtype = "float64",
        epsilon = epsilon, affine = true })
    instance64:load_state_dict({ weight = weight64, bias = bias64 })
    local instance_expected = reference(channels)
    close(instance64(input64), shape, instance_expected, 1e-12)
    local compiled64 = sm.jit(function(x, w, b)
        return sm.nn.group_norm(x, { groups = 2, weight = w, bias = b, epsilon = epsilon })
    end)
    close(compiled64(input64, weight64, bias64), shape, expected, 1e-12)
    local float_weight = sm.tensor(scales, { channels }, { device = device })
    local mixed = sm.nn.group_norm(input64, { groups = 2, weight = float_weight, bias = bias64, epsilon = epsilon })
    assert(mixed:dtype() == "float64")
    close(mixed, shape, expected, 1e-12)
end
print("PASS " .. device .. " GroupNorm and InstanceNorm values, gradients, layouts, float64, BF16, JIT, and module state")
