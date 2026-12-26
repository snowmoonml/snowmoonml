-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local broadcast = require("snowmoon.ops.broadcast")
local cpu = require("snowmoon.backend.cpu.elementwise")
local cuda = require("snowmoon.backend.cuda.elementwise")
local metal = require("snowmoon.backend.metal.ops")
local rocm = require("snowmoon.backend.rocm.ops")
local dtype = require("snowmoon.core.dtype")
local gradients = require("snowmoon.ops.gradients")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")
local op = registry.call
ffi.cdef "double erf(double x);"
ffi.cdef[[
double log1p(double x);
double expm1(double x);
double asinh(double x);
double acosh(double x);
double erfc(double x);
double cbrt(double x);
double exp2(double x);
double atan2(double y, double x);
double atanh(double x);
]]

-- These rules multiply by an elementwise partial before reverse-mode unbroadcasting.
-- The same local partial acts on the corresponding forward tangent.
local function directional(rule, arity, mask)
    return function(tangents, result, plan, ...)
        local node = { arguments = { ... }, plan = plan }
        local total
        for slot = 1, arity do
            if tangents[slot] and slot ~= mask then
                node.parents = { [slot] = true }
                local partials = { rule(tangents[slot], node, result) }
                local partial = partials[slot]
                total = total and total + partial or partial
            end
        end
        if not total then return tensor.full_like(result, 0) end
        local shape = result:shape()
        return layout.same_shape(total:shape(), shape) and total or total:expand(shape)
    end
end

local function register(name, arity, forward, options)
    options = options or {}
    local derivative = type(options.higher_order) == "function" and options.higher_order or options.backward
    registry.define{
        name = name,
        arity = arity,
        internal = options.internal,
        shape = broadcast.shape,
        forward = { cpu = forward, cuda = cuda.operation(options.cuda_operation or name),
            metal = metal.pointwise(options.cuda_operation or name), rocm = rocm.pointwise(options.cuda_operation or name) },
        scalars = true,
        float64 = true,
        activation_output = options.activation_output,
        inplace = options.inplace,
        metamethod = options.metamethod,
        backward = options.backward,
        jvp = derivative and directional(derivative, arity, options.mask_argument) or false,
        higher_order = options.higher_order,
        save_inputs = options.save_inputs,
        save_output = options.save_output,
        mask_argument = options.mask_argument,
        boolean_mask = options.boolean_mask,
        pointwise = options.pointwise,
    }
end

local function binary(name, operation, options)
    options.inplace, options.pointwise = true, operation
    if options.higher_order == nil then options.higher_order = true end
    register(name, 2, cpu.binary(operation), options)
end

local function unary(name, operation, options)
    options.inplace, options.pointwise = true, operation
    options.higher_order = true
    register(name, 1, cpu.unary(operation), options)
end

local function mul_partial(gradient, state, node, slot)
    local parent = node.parents[slot]
    if not parent then return end
    local other = 3 - slot
    local source = node.arguments[other]
    local rows, columns = state.shape[1], state.shape[2]
    local target = tensor.state(parent).shape
    local axis
    if #target == 1 and target[1] == columns then
        axis = 1
    elseif #target == 2 then
        if target[1] == 1 and target[2] == columns then axis = 1
        elseif target[1] == rows and target[2] == 1 then axis = 2 end
    end
    if axis and state.shape[axis] > 1 and tensor.state(source) then
        return op("mul_sum_gradient", gradient, source, axis, target, node.plan.input_strides[other])
    end
    return gradient * source
end

local function add(a, b) return a + b end
local function add_backward(g) return g, g end

binary("add", add, { metamethod = "__add", backward = add_backward })
registry.define{
    name = "add3", arity = 3, internal = true,
    shape = broadcast.shape,
    forward = { cpu = cpu.add3, cuda = cuda.operation("add3") },
    backward = function(gradient, node)
        local partials = {}
        for slot = 1, 3 do
            local parent = node.parents[slot]
            if parent then partials[slot] = gradients.to_shape(gradient, tensor.state(parent).shape) end
        end
        return unpack(partials)
    end,
    higher_order = true,
    jvp = function(tangents, result)
        local total
        local shape = result:shape()
        for slot = 1, 3 do
            local tangent = tangents[slot]
            if tangent then
                local value = layout.same_shape(tangent:shape(), shape) and tangent or tangent:expand(shape)
                total = total and total + value or value
            end
        end
        if not total then return tensor.full_like(result, 0) end
        return total
    end,
}
register("linear_bias", 2, cpu.binary(add), {
    internal = true, activation_output = true, cuda_operation = "add", backward = add_backward,
    higher_order = true,
})
binary("sub", function(a, b) return a - b end, {
    metamethod = "__sub", backward = function(g) return g, -g end,
})
binary("mul", function(a, b) return a * b end, {
    metamethod = "__mul", save_inputs = gradients.save_other,
    higher_order = function(g, node)
        local a, b = unpack(node.arguments)
        return node.parents[1] and g * b, node.parents[2] and g * a
    end,
    backward = function(g, node)
        local state = tensor.state(g)
        if state.buffer.device == "cuda" and state.buffer.dtype == "float32" and #state.shape == 2
            and state.shape[1] > 0 and state.shape[2] > 0 and state.shape[1] <= 128 and state.shape[2] <= 128 then
            return mul_partial(g, state, node, 1), mul_partial(g, state, node, 2)
        end
        local a, b = unpack(node.arguments)
        return node.parents[1] and g * b, node.parents[2] and g * a
    end,
})
binary("div", function(a, b) return a / b end, {
    metamethod = "__div",
    save_inputs = function(parents) return parents[2] and { 1, 2 } or { 2 } end,
    backward = function(g, node)
        local a, b = unpack(node.arguments)
        return node.parents[1] and g / b, node.parents[2] and -(g / b) * (a / b)
    end,
})
binary("pow", function(a, b) return a ^ b end, {
    metamethod = "__pow", save_inputs = { 1, 2 },
    save_output = function(parents) return parents[2] ~= nil end,
    backward = function(g, node, output)
        local a, b = unpack(node.arguments)
        if type(a) == "number" then a = dtype.scalar(a, g:dtype()) end
        if type(b) == "number" then b = dtype.scalar(b, g:dtype()) end
        local left, right
        if node.parents[1] then
            local is_number = type(b) == "number"
            local exponent = is_number and b - 1 or op("sub", b, 1)
            local zero = is_number and (b == 0 and 1 or 0) or op("eq", b, 0)
            left = op("where", zero, 0, g * b * op("pow", a, exponent))
        end
        if node.parents[2] then
            local is_number = type(a) == "number"
            local zero_base = is_number and (a == 0 and 1 or 0) or op("eq", a, 0)
            local logarithm = is_number and math.log(a) or op("log", a)
            right = op("where", zero_base * op("lt", 0, b), 0, g * output * logarithm)
        end
        return left, right
    end,
})

local function extrema_backward(g, node, maximum)
    local a, b = unpack(node.arguments)
    local tied = op("where", op("eq", a, b), g * 0.5, 0)
    local less, greater = op("lt", a, b), op("lt", b, a)
    local left_mask, right_mask = less, greater
    if maximum then
        left_mask, right_mask = greater, less
    end
    return op("where", left_mask, g, tied), op("where", right_mask, g, tied)
end

binary("maximum", function(a, b) return (a ~= a or a >= b) and a or b end, {
    save_inputs = { 1, 2 }, backward = function(g, node) return extrema_backward(g, node, true) end,
})
binary("minimum", function(a, b) return (a ~= a or a <= b) and a or b end, {
    save_inputs = { 1, 2 }, backward = function(g, node) return extrema_backward(g, node, false) end,
})

unary("neg", function(a) return -a end, { metamethod = "__unm", backward = function(g) return -g end })
unary("exp", math.exp, { save_output = true, backward = function(g, _, output) return g * output end })
unary("log", math.log, { save_inputs = { 1 }, backward = function(g, node) return g / node.arguments[1] end })
unary("log1p", ffi.C.log1p, {
    save_inputs = { 1 }, backward = function(g, node) return g / (1 + node.arguments[1]) end,
})
unary("expm1", ffi.C.expm1, {
    save_inputs = { 1 }, backward = function(g, node) return g * node.arguments[1]:exp() end,
})
register("logaddexp", 2, cpu.binary(function(a, b)
    if a ~= a or b ~= b then return 0 / 0 end
    if a == b and math.abs(a) == math.huge then return a end
    return math.max(a, b) + ffi.C.log1p(math.exp(-math.abs(a - b)))
end), {
    save_inputs = { 1, 2 }, higher_order = true,
    backward = function(g, node)
        local a, b = unpack(node.arguments)
        return node.parents[1] and g * (-op("logaddexp", 0, b - a)):exp(),
            node.parents[2] and g * (-op("logaddexp", 0, a - b)):exp()
    end,
})
register("weighted_log_probability", 2, cpu.binary(function(weight, logp)
    if weight == 0 and logp == -math.huge then return 0 end
    return weight * logp
end), {
    internal = true, save_inputs = gradients.save_other, higher_order = true,
    backward = function(g, node)
        local weight, logp = unpack(node.arguments)
        return node.parents[1] and g * logp, node.parents[2] and g * weight
    end,
})
unary("sqrt", math.sqrt, { save_output = true, backward = function(g, _, output) return g / (2 * output) end })
unary("sin", math.sin, {
    save_inputs = { 1 }, backward = function(g, node) return g * op("cos", node.arguments[1]) end,
})
unary("cos", math.cos, {
    save_inputs = { 1 }, backward = function(g, node) return -g * op("sin", node.arguments[1]) end,
})
unary("tan", math.tan, {
    save_output = true, backward = function(g, _, output) return g * (1 + output * output) end,
})
unary("asin", math.asin, {
    save_inputs = { 1 },
    backward = function(g, node)
        local value = node.arguments[1]
        return g / op("sqrt", 1 - value * value)
    end,
})
unary("acos", math.acos, {
    save_inputs = { 1 },
    backward = function(g, node)
        local value = node.arguments[1]
        return -g / op("sqrt", 1 - value * value)
    end,
})
unary("atanh", ffi.C.atanh, {
    save_inputs = { 1 },
    backward = function(g, node)
        local value = node.arguments[1]
        return g / (1 - value * value)
    end,
})
unary("atan", math.atan, {
    save_inputs = { 1 },
    backward = function(g, node)
        local value = node.arguments[1]
        return g / (1 + value * value)
    end,
})
unary("sinh", math.sinh, {
    save_inputs = { 1 }, backward = function(g, node) return g * op("cosh", node.arguments[1]) end,
})
unary("cosh", math.cosh, {
    save_inputs = { 1 }, backward = function(g, node) return g * op("sinh", node.arguments[1]) end,
})
unary("asinh", ffi.C.asinh, {
    save_inputs = { 1 },
    backward = function(g, node)
        local value = node.arguments[1]
        return g / op("sqrt", 1 + value * value)
    end,
})
unary("acosh", ffi.C.acosh, {
    save_inputs = { 1 },
    backward = function(g, node)
        local value = node.arguments[1]
        return g / op("sqrt", value * value - 1)
    end,
})
unary("erfc", ffi.C.erfc, {
    save_inputs = { 1 },
    backward = function(g, node)
        local value = node.arguments[1]
        return g * (-2 / math.sqrt(math.pi)) * op("exp", -(value * value))
    end,
})
unary("cbrt", ffi.C.cbrt, {
    save_output = true,
    backward = function(g, _, output) return g / (3 * output * output) end,
})
unary("exp2", ffi.C.exp2, {
    save_output = true,
    backward = function(g, _, output) return g * math.log(2) * output end,
})
local function sinc_forward(value)
    if value == 0 then return 1 end
    local angle = math.pi * value
    return math.sin(angle) / angle
end
unary("sinc", sinc_forward, {
    save_inputs = { 1 },
    backward = function(g, node)
        local value = node.arguments[1]
        local zero = value:eq(0)
        local safe = op("where", zero, 1, value)
        local angle = safe * math.pi
        local derivative = math.pi * (angle * op("cos", angle) - op("sin", angle)) / (angle * angle)
        return g * op("where", zero, 0, derivative)
    end,
})
local function nan_extreme_backward(g, node, maximum)
    local a, b = unpack(node.arguments)
    local a_nan = 1 - op("eq", a, a)
    local b_nan = 1 - op("eq", b, b)
    local less, greater = op("lt", a, b), op("lt", b, a)
    local tie = 1 - greater - less
    local a_pref = maximum and greater or less
    local b_pref = maximum and less or greater
    local a_weight = (1 - a_nan) * (b_nan + (1 - b_nan) * (a_pref + 0.5 * tie))
    local b_weight = (1 - b_nan) * (a_nan + (1 - a_nan) * (b_pref + 0.5 * tie))
    return node.parents[1] and g * a_weight or nil, node.parents[2] and g * b_weight or nil
end
binary("fmax", function(a, b)
    if a ~= a then return b end
    if b ~= b then return a end
    return a >= b and a or b
end, {
    save_inputs = { 1, 2 }, backward = function(g, node) return nan_extreme_backward(g, node, true) end,
})
binary("fmin", function(a, b)
    if a ~= a then return b end
    if b ~= b then return a end
    return a <= b and a or b
end, {
    save_inputs = { 1, 2 }, backward = function(g, node) return nan_extreme_backward(g, node, false) end,
})
binary("atan2", ffi.C.atan2, {
    save_inputs = { 1, 2 },
    backward = function(g, node)
        local y, x = unpack(node.arguments)
        local denominator = y * y + x * x
        return node.parents[1] and g * x / denominator or nil,
            node.parents[2] and -g * y / denominator or nil
    end,
})
unary("tanh", math.tanh, { save_output = true, activation_output = true, backward = function(g, _, output) return g * (1 - output * output) end })
local function sigmoid_backward(gradient, input)
    local tail = math.exp(-math.abs(input))
    local denominator = 1 + tail
    return gradient * (tail / (denominator * denominator))
end

register("sigmoid_backward", 2, cpu.binary(sigmoid_backward), {
    internal = true, pointwise = sigmoid_backward, higher_order = true, save_inputs = { 1, 2 },
    backward = function(g, node)
        local seed, input = unpack(node.arguments)
        local slope = op("sigmoid_backward", 1, input)
        return node.parents[1] and g * slope,
            node.parents[2] and g * seed * slope * (1 - 2 * input:sigmoid())
    end,
})
unary("sigmoid", function(input)
    local tail = math.exp(-math.abs(input))
    return input >= 0 and 1 / (1 + tail) or tail / (1 + tail)
end, {
    save_inputs = { 1 }, activation_output = true,
    backward = function(g, node) return op("sigmoid_backward", g, node.arguments[1]) end,
})
unary("softplus", function(input)
    return (input > 0 and input or 0) + ffi.C.log1p(math.exp(-math.abs(input)))
end, {
    save_inputs = { 1 },
    backward = function(g, node) return g * node.arguments[1]:sigmoid() end,
})
unary("erf", function(value) return ffi.C.erf(value) end, {
    save_inputs = { 1 },
    backward = function(g, node)
        local x = node.arguments[1]
        return g * (2 / math.sqrt(math.pi)) * (-(x * x)):exp()
    end,
})
unary("abs", math.abs, {
    save_inputs = { 1 },
    backward = function(g, node)
        local a = node.arguments[1]
        return op("where", op("lt", 0, a), g, op("where", op("lt", a, 0), -g, 0))
    end,
})

local function comparison(name, operation)
    register(name, 2, cpu.binary(operation), { pointwise = operation })
end
comparison("eq", function(a, b) return a == b and 1 or 0 end)
comparison("lt", function(a, b) return a < b and 1 or 0 end)
comparison("le", function(a, b) return a <= b and 1 or 0 end)
register("where", 3, cpu.where, {
    pointwise = function(mask, yes, no) return mask ~= 0 and yes or no end,
    mask_argument = 1, boolean_mask = true, save_inputs = { 1 }, higher_order = true,
    backward = function(g, node)
        local mask = node.arguments[1]
        return nil, node.parents[2] and op("where", mask, g, 0), node.parents[3] and op("where", mask, 0, g)
    end,
})
