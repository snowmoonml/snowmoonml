-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local causal_mask = require("snowmoon.ops.composites.causal_mask")
local files = require("snowmoon.core.checkpoint_file")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local proto = require("snowmoon.jit.onnx_proto")
local spatial = require("snowmoon.jit.onnx_lower_spatial")
local rope_lower = require("snowmoon.jit.onnx_lower_rope")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")
local trace = require("snowmoon.jit.trace")

local unary = { neg = "Neg", abs = "Abs", exp = "Exp", log = "Log", sqrt = "Sqrt", tanh = "Tanh",
    sigmoid = "Sigmoid", softplus = "Softplus", erf = "Erf",
    sin = "Sin", cos = "Cos", tan = "Tan", asin = "Asin", acos = "Acos", atan = "Atan",
    sinh = "Sinh", cosh = "Cosh", asinh = "Asinh", acosh = "Acosh", atanh = "Atanh" }
local binary = { add = "Add", sub = "Sub", mul = "Mul", div = "Div", pow = "Pow", matmul = "MatMul",
    minimum = "Min", maximum = "Max" }
local comparison = { eq = "Equal", lt = "Less", le = "LessOrEqual" }
local reduction = { sum = "ReduceSum", mean = "ReduceMean", max = "ReduceMax", min = "ReduceMin" }
local aliases = { detach = true, to = true, clone = true }

local function zero_based(axes)
    local values = {}
    for i, axis in ipairs(axes) do values[i] = axis - 1 end
    return values
end

local function names(requested, count, prefix, used)
    if requested ~= nil then
        assert(layout.dense_length(requested, "ONNX " .. prefix .. " names", function(name) return type(name) == "string" end)
            == count, "ONNX " .. prefix .. " names must match the number of tensors")
    end
    local result = {}
    for i = 1, count do
        local name = requested and requested[i] or (prefix .. i)
        assert(type(name) == "string" and name:match("^[%a_][%w_.-]*$") and name:sub(1, 10) ~= "_snowmoon_",
            "invalid ONNX " .. prefix .. " name: " .. tostring(name))
        assert(not used[name], "duplicate ONNX value name: " .. name)
        used[name], result[i] = true, name
    end
    return result
end

local function info(name, shape, format)
    assert(proto.types[format], "unsupported ONNX dtype: " .. tostring(format))
    return { name = name, shape = shape, dtype = format }
end

local function tensor_info(name, value)
    local state = tensor.state(value)
    return info(name, state.shape, state.buffer.dtype)
end

local function lower(graph, examples, options)
    local model = { nodes = {}, initializers = {}, inputs = {}, outputs = {} }
    local values, used = {}, {}
    local input_names = names(options.input_names, #examples, "input", used)
    local output_names = names(options.output_names, #graph.outputs, "output", used)
    for i, example in ipairs(examples) do
        local input = tensor_info(input_names[i], example)
        values[i], model.inputs[i] = input, input
    end

    local function initializer(value)
        local name = "_snowmoon_const" .. (#model.initializers + 1)
        model.initializers[#model.initializers + 1] = { name = name, value = value }
        return tensor_info(name, value)
    end
    for i, constant in ipairs(graph.constants) do values[-i] = initializer(constant) end

    local function emit(op, inputs, output, attributes)
        local names = {}
        for i, value in ipairs(inputs) do names[i] = value.name end
        assert(output ~= nil, "ONNX internal emit missing output for " .. tostring(op))
        local outputs = output.name ~= nil and { output } or output
        local output_names = {}
        for i, value in ipairs(outputs) do output_names[i] = value.name end
        model.nodes[#model.nodes + 1] = { op = op, inputs = names, outputs = output_names, attributes = attributes }
    end

    local function scalar(value, format)
        return initializer(tensor.full({}, value, { dtype = format or "float32" }))
    end
    local function indices(values, shape, format)
        return initializer(tensor.new_indices(values, shape, { dtype = format }))
    end
    local function cast(input, output, format)
        emit("Cast", { input }, output, { { "to", proto.types[format] } })
    end

    local function translate(node, output)
        local kind, args, refs = node.name, node.args, node.refs
        local function arg(i, format)
            if refs[i] then return values[refs[i]] end
            assert(type(args[i]) == "number" or type(args[i]) == "boolean",
                "missing ONNX operand for " .. kind)
            return scalar(args[i], format)
        end
        local function math_arg(i, format)
            local value = arg(i, format or output.dtype)
            assert(value.dtype == "float32" or value.dtype == "float64"
                or value.dtype == "float16" or value.dtype == "bfloat16",
                "ONNX " .. kind .. " requires floating-point operands")
            return value
        end
        local env = { arg = arg, math_arg = math_arg, emit = emit, indices = indices, cast = cast,
            initializer = initializer, scalar = scalar }
        if spatial.kinds[kind] then return spatial.translate(env, kind, args, output) end
        if rope_lower.kinds[kind] then return rope_lower.translate(env, kind, args, output) end
        if kind == "recurrent_zero_state" or kind == "recurrent_zero_states" then
            local zeros = tensor.full(output.shape, 0, { dtype = output.dtype })
            emit("Identity", { initializer(zeros) }, output)
        elseif unary[kind] then
            emit(unary[kind], { math_arg(1, output.dtype) }, output)
        elseif binary[kind] then
            emit(binary[kind], { math_arg(1, output.dtype), math_arg(2, output.dtype) }, output)
        elseif kind == "erfc" then
            local source = math_arg(1, output.dtype)
            local error_value = { name = output.name .. "_erf" }
            emit("Erf", { source }, error_value)
            local one = scalar(1, output.dtype)
            emit("Sub", { one, error_value }, output)
        elseif kind == "exp2" then
            local source = math_arg(1, output.dtype)
            local base = scalar(2, output.dtype)
            emit("Pow", { base, source }, output)
        elseif kind == "atan2" then
            local y, x = math_arg(1, output.dtype), math_arg(2, output.dtype)
            local zero, one = scalar(0, output.dtype), scalar(1, output.dtype)
            local pi, half_pi = scalar(math.pi, output.dtype), scalar(math.pi / 2, output.dtype)
            local x_zero, x_neg, y_neg, y_pos = { name = output.name .. "_x_zero" },
                { name = output.name .. "_x_neg" }, { name = output.name .. "_y_neg" },
                { name = output.name .. "_y_pos" }
            emit("Equal", { x, zero }, x_zero)
            emit("Less", { x, zero }, x_neg)
            emit("Less", { y, zero }, y_neg)
            emit("Less", { zero, y }, y_pos)
            local safe_x, ratio, base = { name = output.name .. "_safe_x" }, { name = output.name .. "_ratio" },
                { name = output.name .. "_base" }
            emit("Where", { x_zero, one, x }, safe_x)
            emit("Div", { y, safe_x }, ratio)
            emit("Atan", { ratio }, base)
            local not_y_neg, add_cond, sub_cond = { name = output.name .. "_not_y_neg" },
                { name = output.name .. "_add_cond" }, { name = output.name .. "_sub_cond" }
            emit("Not", { y_neg }, not_y_neg)
            emit("And", { x_neg, not_y_neg }, add_cond)
            emit("And", { x_neg, y_neg }, sub_cond)
            local add_val, sub_val, first, second = { name = output.name .. "_add" },
                { name = output.name .. "_sub" }, { name = output.name .. "_first" },
                { name = output.name .. "_second" }
            emit("Add", { base, pi }, add_val)
            emit("Sub", { base, pi }, sub_val)
            emit("Where", { add_cond, add_val, base }, first)
            emit("Where", { sub_cond, sub_val, first }, second)
            local x0_neg, x0_pos = { name = output.name .. "_x0_neg" }, { name = output.name .. "_x0_pos" }
            emit("And", { x_zero, y_neg }, x0_neg)
            emit("And", { x_zero, y_pos }, x0_pos)
            local neg_half, with_neg, with_pos = { name = output.name .. "_neg_half" },
                { name = output.name .. "_with_neg" }, { name = output.name .. "_with_pos" }
            emit("Where", { x0_neg, scalar(-math.pi / 2, output.dtype), zero }, neg_half)
            emit("Where", { x0_pos, half_pi, neg_half }, with_pos)
            emit("Where", { x_zero, with_pos, second }, output)
        elseif kind == "expm1" then
            local source = math_arg(1, output.dtype)
            local exponent = { name = output.name .. "_exp" }
            emit("Exp", { source }, exponent)
            emit("Sub", { exponent, scalar(1, output.dtype) }, output)
        elseif kind == "log1p" then
            local source = math_arg(1, output.dtype)
            local shifted = { name = output.name .. "_shifted" }
            emit("Add", { source, scalar(1, output.dtype) }, shifted)
            emit("Log", { shifted }, output)
        elseif kind == "cbrt" then
            local source = math_arg(1, output.dtype)
            local absolute, root, sign = { name = output.name .. "_abs" },
                { name = output.name .. "_root" }, { name = output.name .. "_sign" }
            emit("Abs", { source }, absolute)
            emit("Pow", { absolute, scalar(1 / 3, output.dtype) }, root)
            emit("Sign", { source }, sign)
            emit("Mul", { sign, root }, output)
        elseif kind == "sinc" then
            local source = math_arg(1, output.dtype)
            local argument, sine, quotient, zero_mask = { name = output.name .. "_argument" },
                { name = output.name .. "_sin" }, { name = output.name .. "_quotient" },
                { name = output.name .. "_zero" }
            emit("Mul", { source, scalar(math.pi, output.dtype) }, argument)
            emit("Sin", { argument }, sine)
            emit("Div", { sine, argument }, quotient)
            emit("Equal", { source, scalar(0, output.dtype) }, zero_mask)
            emit("Where", { zero_mask, scalar(1, output.dtype), quotient }, output)
        elseif kind == "binary_cross_entropy_elements" then
            local logits, targets = math_arg(1, output.dtype), math_arg(2, output.dtype)
            local weight, positive = arg(3, output.dtype), arg(4, output.dtype)
            local one = scalar(1, output.dtype)
            local neg_logits, softplus_logits, softplus_neg = { name = output.name .. "_neg" },
                { name = output.name .. "_softplus" }, { name = output.name .. "_softplus_neg" }
            emit("Neg", { logits }, neg_logits)
            emit("Softplus", { logits }, softplus_logits)
            emit("Softplus", { neg_logits }, softplus_neg)
            local one_minus_target, positive_target = { name = output.name .. "_one_minus_target" },
                { name = output.name .. "_positive_target" }
            emit("Sub", { one, targets }, one_minus_target)
            emit("Mul", { positive, targets }, positive_target)
            local first, second, combined = { name = output.name .. "_negative_term" },
                { name = output.name .. "_positive_term" }, { name = output.name .. "_combined" }
            emit("Mul", { one_minus_target, softplus_logits }, first)
            emit("Mul", { positive_target, softplus_neg }, second)
            emit("Add", { first, second }, combined)
            emit("Mul", { weight, combined }, output)
        elseif kind == "fmax" or kind == "fmin" then
            local left, right = math_arg(1, output.dtype), math_arg(2, output.dtype)
            local left_nan, right_nan = { name = output.name .. "_left_nan" },
                { name = output.name .. "_right_nan" }
            local full, pick_right = { name = output.name .. "_full" }, { name = output.name .. "_pick_right" }
            emit("IsNaN", { left }, left_nan)
            emit("IsNaN", { right }, right_nan)
            emit(kind == "fmax" and "Max" or "Min", { left, right }, full)
            emit("Where", { left_nan, right, full }, pick_right)
            emit("Where", { right_nan, left, pick_right }, output)
        elseif kind == "silu" then
            local source = math_arg(1, output.dtype)
            local sigmoid = { name = output.name .. "_sigmoid" }
            emit("Sigmoid", { source }, sigmoid)
            emit("Mul", { source, sigmoid }, output)
        elseif comparison[kind] then
            local mask = { name = output.name .. "_mask" }
            emit(comparison[kind], { math_arg(1, output.dtype), math_arg(2, output.dtype) }, mask)
            cast(mask, output, output.dtype)
        elseif kind == "isnan" or kind == "isinf" then
            local source = arg(1)
            assert(source.dtype == "float32" or source.dtype == "float64"
                or source.dtype == "float16" or source.dtype == "bfloat16",
                "ONNX " .. kind .. " requires floating-point input")
            emit(kind == "isnan" and "IsNaN" or "IsInf", { source }, output)
        elseif kind == "isfinite" then
            local source = arg(1)
            assert(source.dtype == "float32" or source.dtype == "float64"
                or source.dtype == "float16" or source.dtype == "bfloat16",
                "ONNX isfinite requires floating-point input")
            local nan, inf, either = { name = output.name .. "_nan" },
                { name = output.name .. "_inf" }, { name = output.name .. "_either" }
            emit("IsNaN", { source }, nan)
            emit("IsInf", { source }, inf)
            emit("Or", { nan, inf }, either)
            emit("Not", { either }, output)
        elseif kind == "logaddexp" then
            local left, right = math_arg(1, output.dtype), math_arg(2, output.dtype)
            local maximum, difference, magnitude = { name = output.name .. "_maximum" },
                { name = output.name .. "_difference" }, { name = output.name .. "_magnitude" }
            local negative, exponent, shifted, logarithm = { name = output.name .. "_negative" },
                { name = output.name .. "_exp" }, { name = output.name .. "_shifted" },
                { name = output.name .. "_log" }
            emit("Max", { left, right }, maximum)
            emit("Sub", { left, right }, difference)
            emit("Abs", { difference }, magnitude)
            emit("Neg", { magnitude }, negative)
            emit("Exp", { negative }, exponent)
            emit("Add", { exponent, scalar(1, output.dtype) }, shifted)
            emit("Log", { shifted }, logarithm)
            emit("Add", { maximum, logarithm }, output)
        elseif kind == "where" then
            local mask = arg(1)
            if mask.dtype ~= "bool" then
                local boolean = { name = output.name .. "_mask" }
                cast(mask, boolean, "bool")
                mask = boolean
            end
            emit("Where", { mask, math_arg(2, output.dtype), math_arg(3, output.dtype) }, output)
        elseif kind == "cast" then
            cast(arg(1), output, output.dtype)
        elseif aliases[kind] then
            emit("Identity", { arg(1) }, output)
        elseif kind == "permute" or kind == "transpose" then
            local source, permutation = arg(1), args[2]
            if kind == "transpose" then
                permutation = {}
                for i = 1, #source.shape do permutation[i] = i end
                local a, b = args[2], args[3]
                permutation[a], permutation[b] = b, a
            end
            emit("Transpose", { source }, output, { { "perm", zero_based(permutation) } })
        elseif kind == "reshape" or kind == "expand" then
            local op = kind == "reshape" and "Reshape" or "Expand"
            emit(op, { arg(1), indices(output.shape) }, output, kind == "reshape" and { { "allowzero", 1 } } or nil)
        elseif kind == "unsqueeze" then
            local source, axis = arg(1), args[2]
            local rank = #source.shape
            assert(type(axis) == "number" and axis % 1 == 0, "ONNX unsqueeze axis must be an integer")
            if axis < 0 then axis = rank + 2 + axis end
            assert(axis >= 1 and axis <= rank + 1, "ONNX unsqueeze axis is out of range")
            emit("Unsqueeze", { source, indices({ axis - 1 }) }, output)
        elseif kind == "squeeze" then
            local source, axis = arg(1), args[2]
            local rank = #source.shape
            if axis == nil then
                local axes = {}
                for index = 1, rank do
                    if source.shape[index] == 1 then axes[#axes + 1] = index - 1 end
                end
                if #axes == 0 then
                    emit("Identity", { source }, output)
                else
                    emit("Squeeze", { source, indices(axes, { #axes }, "int64") }, output)
                end
            else
                assert(type(axis) == "number" and axis % 1 == 0, "ONNX squeeze axis must be an integer")
                if axis < 0 then axis = rank + axis + 1 end
                assert(axis >= 1 and axis <= rank, "ONNX squeeze axis is out of range")
                if source.shape[axis] == 1 then
                    emit("Squeeze", { source, indices({ axis - 1 }) }, output)
                else
                    assert(layout.same_shape(source.shape, output.shape), "ONNX squeeze output shape mismatch")
                    emit("Identity", { source }, output)
                end
            end
        elseif kind == "pool2d" then
            local source = math_arg(1, output.dtype)
            local kh, kw, sh, sw, ph, pw = args[2], args[3], args[4], args[5], args[6], args[7]
            local maximum, include_padding, ceil_mode = args[8], args[9], args[10]
            assert(#source.shape == 4, "ONNX pool2d expects [batch, height, width, channels]")
            assert(output.shape[2] > 0 and output.shape[3] > 0,
                "ONNX pool2d requires positive output spatial extents")
            local nchw, pooled = { name = output.name .. "_nchw" }, { name = output.name .. "_pooled" }
            emit("Transpose", { source }, nchw, { { "perm", { 0, 3, 1, 2 } } })
            local attrs = {
                { "kernel_shape", { kh, kw } }, { "strides", { sh, sw } }, { "pads", { ph, pw, ph, pw } },
                { "ceil_mode", ceil_mode and 1 or 0 },
            }
            if maximum then
                emit("MaxPool", { nchw }, pooled, attrs)
            elseif ceil_mode and include_padding then
                local padded_input = { name = output.name .. "_padded" }
                local padded_nchw = { name = output.name .. "_padded_nchw" }
                emit("Pad", { source, indices({ 0, ph, pw, 0, 0, ph, pw, 0 }, { 8 }, "int64"),
                    scalar(0, output.dtype) }, padded_input)
                emit("Transpose", { padded_input }, padded_nchw, { { "perm", { 0, 3, 1, 2 } } })
                emit("AveragePool", { padded_nchw }, pooled,
                    { { "kernel_shape", { kh, kw } }, { "strides", { sh, sw } }, { "pads", { 0, 0, 0, 0 } },
                      { "ceil_mode", 1 }, { "count_include_pad", 0 } })
            else
                attrs[#attrs + 1] = { "count_include_pad", (not ceil_mode and include_padding) and 1 or 0 }
                emit("AveragePool", { nchw }, pooled, attrs)
            end
            emit("Transpose", { pooled }, output, { { "perm", { 0, 2, 3, 1 } } })
        elseif kind == "pool3d" then
            local source = math_arg(1, output.dtype)
            local kernel, strides, padding, dilation = args[2], args[3], args[4], args[5]
            local maximum, ceil_mode, include_padding, divisor = args[6], args[7], args[8], args[9]
            assert(divisor == nil, "ONNX pool3d does not support divisor_override")
            assert(#source.shape == 5, "ONNX pool3d expects [batch, depth, height, width, channels]")
            assert(output.shape[2] > 0 and output.shape[3] > 0 and output.shape[4] > 0,
                "ONNX pool3d requires positive output spatial extents")
            if not maximum then
                assert(dilation[1] == 1 and dilation[2] == 1 and dilation[3] == 1,
                    "ONNX average pool3d does not support dilation")
            end
            local ncdhw, pooled = { name = output.name .. "_ncdhw" }, { name = output.name .. "_pooled" }
            emit("Transpose", { source }, ncdhw, { { "perm", { 0, 4, 1, 2, 3 } } })
            local attrs = {
                { "kernel_shape", kernel }, { "strides", strides },
                { "pads", { padding[1], padding[2], padding[3], padding[1], padding[2], padding[3] } },
                { "ceil_mode", ceil_mode and 1 or 0 },
            }
            if maximum then
                attrs[#attrs + 1] = { "dilations", dilation }
                emit("MaxPool", { ncdhw }, pooled, attrs)
            else
                attrs[#attrs + 1] = { "count_include_pad", include_padding and 1 or 0 }
                emit("AveragePool", { ncdhw }, pooled, attrs)
            end
            emit("Transpose", { pooled }, output, { { "perm", { 0, 2, 3, 4, 1 } } })
        elseif kind == "stack_axis" then
            emit("Unsqueeze", { arg(1), indices({ args[2] - 1 }) }, output)
        elseif kind == "select" then
            emit("Gather", { arg(1), indices({ args[3] - 1 }, {}) }, output, { { "axis", args[2] - 1 } })
        elseif kind == "gather" or kind == "embedding_lookup" then
            local source, index = arg(1), arg(2)
            if kind == "embedding_lookup" and args[3] then
                local zero = indices({ 0 }, {}, index.dtype)
                local padding = { name = output.name .. "_padding" }
                local shifted = { name = output.name .. "_shifted" }
                local positions = { name = output.name .. "_positions" }
                local gathered = { name = output.name .. "_gathered" }
; emit("Equal", { index, zero }, padding)
                emit("Sub", { index, indices({ 1 }, {}, index.dtype) }, shifted)
                emit("Where", { padding, zero, shifted }, positions)
                emit("Gather", { source, positions }, gathered, { { "axis", 0 } })
                local mask = { name = output.name .. "_mask" }
                emit("Unsqueeze", { padding, indices({ #index.shape }) }, mask)
                emit("Where", { mask, initializer(tensor.full({}, 0, { dtype = output.dtype })), gathered }, output)
            else
                local positions = { name = output.name .. "_positions" }
                emit("Sub", { index, indices({ 1 }, {}, index.dtype) }, positions)
                local op = kind == "gather" and "GatherElements" or "Gather"
                emit(op, { source, positions }, output, { { "axis", kind == "gather" and args[3] - 1 or 0 } })
            end
        elseif kind == "select_class" then
            local source, labels = math_arg(1, output.dtype), arg(2)
            assert(labels.dtype == "int32" or labels.dtype == "int64",
                "ONNX select_class labels must be int32 or int64")
            local positions = { name = output.name .. "_positions" }
            local shifted = { name = output.name .. "_shifted" }
            local selected = { name = output.name .. "_selected" }
            emit("Reshape", { labels, indices({ -1, 1 }, { 2 }, "int64") }, positions)
            emit("Sub", { positions, indices({ 1 }, {}, labels.dtype) }, shifted)
            emit("GatherElements", { source, shifted }, selected, { { "axis", 1 } })
            emit("Reshape", { selected, indices(output.shape, { #output.shape }, "int64") }, output)
        elseif kind == "cross_entropy_targets" then
            local labels = arg(1)
            assert(labels.dtype == "int32" or labels.dtype == "int64",
                "ONNX cross_entropy_targets labels must be int32 or int64")
            local ignored = { name = output.name .. "_ignored" }
            local active = { name = output.name .. "_active" }
            local ignore_scalar = initializer(tensor.full({}, args[3], { dtype = labels.dtype }))
            emit("Equal", { labels, ignore_scalar }, ignored)
            emit("Not", { ignored }, active)
            if refs[2] then
                local mask = values[refs[2]]
                if mask.dtype ~= "bool" then
                    local boolean_mask = { name = output.name .. "_mask" }
                    cast(mask, boolean_mask, "bool")
                    mask = boolean_mask
                end
                local masked = { name = output.name .. "_masked" }
                emit("And", { active, mask }, masked)
                active = masked
            elseif args[2] == 0 or args[2] == false then
                local masked = { name = output.name .. "_masked" }
                local no_mask = initializer(tensor.full({}, false, { dtype = "bool" }))
                emit("And", { active, no_mask }, masked)
                active = masked
            end
            if args[4] then
                cast(active, output, output.dtype)
            else
                local one = initializer(tensor.full({}, 1, { dtype = labels.dtype }))
                emit("Where", { active, labels, one }, output)
            end
        elseif kind == "var" or kind == "std" then
            local source = math_arg(1, output.dtype)
            local rank = #source.shape
            if rank == 0 then
                emit("Sub", { source, source }, output)
            else
                local requested = {}
                if args[2] == nil then
                    for axis = 1, rank do requested[axis] = axis end
                elseif type(args[2]) == "table" then
                    for index, axis in ipairs(args[2]) do requested[index] = axis end
                else
                    requested[1] = args[2]
                end
                local axes, count = {}, 1
                for index, axis in ipairs(requested) do
                    assert(type(axis) == "number" and axis % 1 == 0,
                        "ONNX " .. kind .. " axis must be an integer")
                    if axis < 0 then axis = rank + axis + 1 end
                    assert(axis >= 1 and axis <= rank, "ONNX " .. kind .. " axis is out of range")
                    axes[index] = axis - 1
                    count = count * source.shape[axis]
                end
                if #axes == 0 then
                    emit("Sub", { source, source }, output)
                else
                    local axes_info = indices(axes, { #axes }, "int64")
                    local mean = { name = output.name .. "_mean" }
                    local centered = { name = output.name .. "_centered" }
                    local squared = { name = output.name .. "_squared" }
                    local summed = { name = output.name .. "_summed" }
                    local variance = { name = output.name .. "_variance" }
                    emit("ReduceMean", { source, axes_info }, mean, { { "keepdims", 1 } })
                    emit("Sub", { source, mean }, centered)
                    emit("Mul", { centered, centered }, squared)
                    emit("ReduceSum", { squared, axes_info }, summed,
                        { { "keepdims", args[3] == true and 1 or 0 } })
                    emit("Div", { summed, scalar(count - (args[4] or 0), output.dtype) }, variance)
                    if kind == "var" then emit("Identity", { variance }, output)
                    else emit("Sqrt", { variance }, output) end
                end
            end
        elseif kind == "order_indices" then
            local source = arg(1)
            local axis, count, descending = args[2], args[3], args[4]
            local original_dtype = source.dtype
            if original_dtype == "bool" or original_dtype == "bfloat16" or original_dtype == "float16" then
                local casted = { name = output.name .. "_cast" }
                cast(source, casted, original_dtype == "bool" and "int64" or "float32")
                source = casted
            end
            if count == 0 then
                local empty = initializer(tensor.new({}, output.shape, { dtype = output.dtype }))
                emit("Identity", { empty }, output)
            else
                local values = { name = output.name .. "_values" }
                local indices_value = { name = output.name .. "_indices" }
                local shifted = { name = output.name .. "_shifted" }
                emit("TopK", { source, indices({ count }, { 1 }, "int64") }, { values, indices_value },
                    { { "axis", axis - 1 }, { "largest", descending and 1 or 0 }, { "sorted", 1 } })
                emit("Add", { indices_value, indices({ 1 }, {}, "int64") }, shifted)
                if output.dtype == "int64" then
                    emit("Identity", { shifted }, output)
                else
                    cast(shifted, output, output.dtype)
                end
            end
        elseif kind == "resize_axis_lookup" then
            local source, axis, size, mode, align, lookup_kind = arg(1), args[2], args[3], args[4], args[5], args[6]
            local extent, values = source.shape[axis], {}
            for index = 0, size - 1 do
                if mode == "nearest" then
                    values[index + 1] = math.min(extent - 1, math.floor((index + 0.5) * extent / size)) + 1
                else
                    local coordinate = align and (size == 1 and 0 or index * (extent - 1) / (size - 1))
                        or ((index + 0.5) * extent / size - 0.5)
                    coordinate = math.max(0, math.min(extent - 1, coordinate))
                    local first = math.floor(coordinate)
                    if lookup_kind == 0 then values[index + 1] = first + 1
                    elseif lookup_kind == 1 then values[index + 1] = math.min(first + 1, extent - 1) + 1
                    else values[index + 1] = coordinate - first end
                end
            end
            local shape = {}
            for dimension = 1, #source.shape do shape[dimension] = dimension == axis and size or 1 end
            emit("Identity", { initializer(tensor.new(values, shape, { dtype = output.dtype })) }, output)
        elseif kind == "depthwise2d" then
            local source, weight = math_arg(1, output.dtype), math_arg(2, output.dtype)
            assert(#source.shape == 4 and #weight.shape == 4 and weight.shape[1] == source.shape[4]
                and weight.shape[2] == 3 and weight.shape[3] == 3 and weight.shape[4] == 1,
                "ONNX depthwise2d expects [batch, height, width, channels] and {channels, 3, 3, 1} weights")
            local nchw, kernel, conv = { name = output.name .. "_nchw" }, { name = output.name .. "_kernel" },
                { name = output.name .. "_conv" }
            emit("Transpose", { source }, nchw, { { "perm", { 0, 3, 1, 2 } } })
            emit("Transpose", { weight }, kernel, { { "perm", { 0, 3, 1, 2 } } })
            emit("Conv", { nchw, kernel }, conv, { { "group", source.shape[4] }, { "pads", { 1, 1, 1, 1 } } })
            emit("Transpose", { conv }, output, { { "perm", { 0, 2, 3, 1 } } })
        elseif kind == "quantized_linear" then
            local source = math_arg(1, output.dtype)
            local packed_ref, scales_ref = refs[2], refs[3]
            assert(packed_ref and packed_ref < 0 and scales_ref and scales_ref < 0,
                "ONNX quantized_linear requires constant packed weights and scales")
            local packed, scales = graph.constants[-packed_ref], graph.constants[-scales_ref]
            local features, outputs = source.shape[#source.shape], tensor.state(packed).shape[1]
            local geometry = require("snowmoon.ops.primitives.quantized_linear")
            local plan = geometry(features, outputs, args[4], args[5])
            local host_packed = packed:device() == "cpu" and packed or packed:to("cpu")
            local host_scales = scales:device() == "cpu" and scales or scales:to("cpu")
            if not layout.is_contiguous(tensor.state(host_packed)) then host_packed = host_packed:contiguous() end
            if not layout.is_contiguous(tensor.state(host_scales)) then host_scales = host_scales:contiguous() end
            local dense = tensor.empty({ outputs, features }, "cpu", "float32")
            require("snowmoon.backend.cpu.quantized_linear").unpack(tensor.state(dense),
                tensor.state(host_packed), tensor.state(host_scales), plan)
            emit("MatMul", { source, initializer(dense:transpose(1, 2):contiguous()) }, output)
        elseif kind == "embedding_bag" or kind == "weighted_embedding_bag" then
            local weight, ids, offsets = arg(1), arg(2), arg(3)
            local samples, mode, zero_padding
            if kind == "weighted_embedding_bag" then samples, mode, zero_padding = arg(4), args[5], args[6]
            else mode, zero_padding = args[4], args[5] end
            assert(weight.dtype == "float32", "ONNX embedding_bag requires float32 weights")
            assert(#ids.shape == 1 and #offsets.shape == 1, "ONNX embedding_bag expects flat ids and offsets")
            assert(mode == "sum" or mode == "mean", "ONNX embedding_bag mode must be sum or mean")
            local bags = offsets.shape[1] - 1
            assert(bags >= 0, "ONNX embedding_bag offsets must contain at least one boundary")
            if bags == 0 then
                local empty = initializer(tensor.new({}, output.shape, { dtype = output.dtype }))
                emit("Identity", { empty }, output)
            else
                local index_dtype = ids.dtype
                assert(index_dtype == "int32" or index_dtype == "int64", "ONNX embedding_bag ids must be int32 or int64")
                local rows, raw_rows, padding_mask = { name = output.name .. "_rows" },
                    { name = output.name .. "_raw_rows" }
                if zero_padding then
                    local zero = indices({ 0 }, {}, index_dtype)
                    padding_mask = { name = output.name .. "_padding" }
                    local shifted = { name = output.name .. "_shifted" }
                    local positions = { name = output.name .. "_positions" }
                    local row_mask = { name = output.name .. "_row_mask" }
                    emit("Equal", { ids, zero }, padding_mask)
                    emit("Sub", { ids, indices({ 1 }, {}, index_dtype) }, shifted)
                    emit("Where", { padding_mask, zero, shifted }, positions)
                    emit("Gather", { weight, positions }, raw_rows, { { "axis", 0 } })
                    emit("Unsqueeze", { padding_mask, indices({ 1 }, { 1 }, "int64") }, row_mask)
                    emit("Where", { row_mask, scalar(0, weight.dtype), raw_rows }, rows)
                else
                    local shifted = { name = output.name .. "_shifted" }
                    emit("Sub", { ids, indices({ 1 }, {}, index_dtype) }, shifted)
                    emit("Gather", { weight, shifted }, rows, { { "axis", 0 } })
                end
                if samples then
                    local scales = samples
                    if zero_padding then
                        local safe = { name = output.name .. "_sample_safe" }
                        emit("Where", { padding_mask, scalar(0, samples.dtype), samples }, safe)
                        scales = safe
                    end
                    local expanded, weighted_rows = { name = output.name .. "_sample_values" }, { name = output.name .. "_weighted_rows" }
                    emit("Unsqueeze", { scales, indices({ 1 }, { 1 }, "int64") }, expanded)
                    emit("Mul", { rows, expanded }, weighted_rows)
                    rows = weighted_rows
                end
                local offset_dtype = offsets.dtype
                assert(offset_dtype == "int32" or offset_dtype == "int64",
                    "ONNX embedding_bag offsets must be int32 or int64")
                local token_values = {}
                for position = 0, ids.shape[1] - 1 do token_values[#token_values + 1] = position end
                local token_positions = indices(token_values, { 1, ids.shape[1] }, offset_dtype)
                local mask_rows = {}
                for bag = 0, bags - 1 do
                    local start, finish = { name = output.name .. "_start_" .. bag }, { name = output.name .. "_finish_" .. bag }
                    emit("Slice", { offsets, indices({ bag }, { 1 }, "int64"), indices({ bag + 1 }, { 1 }, "int64"),
                        indices({ 0 }, { 1 }, "int64") }, start)
                    emit("Slice", { offsets, indices({ bag + 1 }, { 1 }, "int64"), indices({ bag + 2 }, { 1 }, "int64"),
                        indices({ 0 }, { 1 }, "int64") }, finish)
                    local after_start, before_finish, membership = { name = output.name .. "_after_start_" .. bag },
                        { name = output.name .. "_before_finish_" .. bag }, { name = output.name .. "_membership_" .. bag }
                    emit("LessOrEqual", { start, token_positions }, after_start)
                    emit("Less", { token_positions, finish }, before_finish)
                    emit("And", { after_start, before_finish }, membership)
                    mask_rows[#mask_rows + 1] = membership
                end
                local membership
                if #mask_rows == 1 then
                    membership = mask_rows[1]
                else
                    membership = { name = output.name .. "_membership" }
                    emit("Concat", mask_rows, membership, { { "axis", 0 } })
                end
                local membership_float, pooled = { name = output.name .. "_membership_float" }, { name = output.name .. "_pooled" }
                cast(membership, membership_float, "float32")
                emit("MatMul", { membership_float, rows }, pooled)
                if mode == "mean" then
                    local lengths = { name = output.name .. "_lengths" }
                    emit("ReduceSum", { membership_float, indices({ 1 }, { 1 }, "int64") }, lengths, { { "keepdims", 1 } })
                    local divisor = lengths
                    if zero_padding then
                        local padding_float, padded_rows = { name = output.name .. "_padding_float" }, { name = output.name .. "_padded_rows" }
                        local padding_counts = { name = output.name .. "_padding_counts" }
                        cast(padding_mask, padding_float, "float32")
                        emit("Mul", { membership_float, padding_float }, padded_rows)
                        emit("ReduceSum", { padded_rows, indices({ 1 }, { 1 }, "int64") }, padding_counts, { { "keepdims", 1 } })
                        divisor = { name = output.name .. "_valid_lengths" }
                        emit("Sub", { lengths, padding_counts }, divisor)
                    end
                    local clipped, normalized = { name = output.name .. "_clipped" }, { name = output.name .. "_normalized" }
                    emit("Max", { divisor, scalar(1, weight.dtype) }, clipped)
                    emit("Div", { pooled, clipped }, normalized)
                    emit("Identity", { normalized }, output)
                else
                    emit("Identity", { pooled }, output)
                end
            end
        elseif kind == "nonzero_fixed" then
            local source, capacity = arg(1), args[2]
            assert(type(capacity) == "number" and capacity >= 0 and capacity % 1 == 0,
                "ONNX nonzero_fixed capacity must be a non-negative integer")
            assert(output.dtype == "int64", "ONNX nonzero_fixed output must be int64")
            local work = source
            if source.dtype == "bool" then
                local casted = { name = output.name .. "_bool_cast" }
                cast(source, casted, "int64")
                work = casted
            elseif source.dtype == "float16" or source.dtype == "bfloat16" then
                local casted = { name = output.name .. "_float_cast" }
                cast(source, casted, "float32")
                work = casted
            end
            if #source.shape == 0 then
                local zero = { name = output.name .. "_zero" }
                local nonzero = { name = output.name .. "_nonzero" }
                emit("Equal", { work, scalar(0, work.dtype) }, zero)
                emit("Not", { zero }, nonzero)
                local numeric = { name = output.name .. "_numeric_flag" }
                cast(nonzero, numeric, "int64")
                emit("Reshape", { numeric, indices({ 1 }, { 1 }, "int64") }, output)
            else
                local nonzero = { name = output.name .. "_nonzero" }
                local transposed = { name = output.name .. "_transposed" }
                local coordinates = { name = output.name .. "_coordinates" }
                local nonzero_shape = { name = output.name .. "_nonzero_shape" }
                local count = { name = output.name .. "_count" }
                emit("NonZero", { work }, nonzero)
                emit("Transpose", { nonzero }, transposed, { { "perm", { 1, 0 } } })
                emit("Add", { transposed, indices({ 1 }, {}, "int64") }, coordinates)
                emit("Shape", { nonzero }, nonzero_shape)
                emit("Slice", { nonzero_shape, indices({ 1 }, { 1 }, "int64"),
                    indices({ 2 }, { 1 }, "int64"), indices({ 0 }, { 1 }, "int64") }, count)
                if capacity == 0 then
                    emit("Identity", { count }, output)
                else
                    local sliced = { name = output.name .. "_sliced" }
                    local sliced_shape = { name = output.name .. "_sliced_shape" }
                    local actual = { name = output.name .. "_actual" }
                    local pad_rows = { name = output.name .. "_pad_rows" }
                    local pads = { name = output.name .. "_pads" }
                    local padded = { name = output.name .. "_padded" }
                    local flat = { name = output.name .. "_flat" }
                    emit("Slice", { coordinates, indices({ 0, 0 }, { 2 }, "int64"), indices({ capacity, #source.shape }, { 2 }, "int64"),
                        indices({ 0, 1 }, { 2 }, "int64") }, sliced)
                    emit("Shape", { sliced }, sliced_shape)
                    emit("Slice", { sliced_shape, indices({ 0 }, { 1 }, "int64"), indices({ 1 }, { 1 }, "int64"),
                        indices({ 0 }, { 1 }, "int64") }, actual)
                    emit("Sub", { indices({ capacity }, { 1 }, "int64"), actual }, pad_rows)
                    local zero_axis = indices({ 0 }, { 1 }, "int64")
                    emit("Concat", { zero_axis, zero_axis, pad_rows, zero_axis }, pads, { { "axis", 0 } })
                    emit("Pad", { sliced, pads, scalar(0, "int64") }, padded)
                    emit("Reshape", { padded, indices({ -1 }, { 1 }, "int64") }, flat)
                    emit("Concat", { count, flat }, output, { { "axis", 0 } })
                end
            end
        elseif kind == "scatter" or kind == "scatter_add" then
            local target, index_tensor, updates = math_arg(1, output.dtype), arg(2), math_arg(3, output.dtype)
            assert(#target.shape >= 1, "ONNX " .. kind .. " requires a rank >= 1 target")
            assert(index_tensor.dtype == "int32" or index_tensor.dtype == "int64",
                "ONNX " .. kind .. " requires int32 or int64 indices")
            local axis = args[4]
            assert(type(axis) == "number", "ONNX " .. kind .. " axis must be an integer")
            local positions = { name = output.name .. "_positions" }
            emit("Sub", { index_tensor, indices({ 1 }, {}, index_tensor.dtype) }, positions)
            local attrs = { { "axis", axis - 1 } }
            if kind == "scatter_add" then
                attrs[#attrs + 1] = { "reduction", "add" }
            else
                attrs[#attrs + 1] = { "reduction", "none" }
            end
            emit("ScatterElements", { target, positions, updates }, output, attrs)
        elseif kind == "argmax" or kind == "argmin" then
            local source, axis, keep = arg(1), args[2], args[3]
            local opname = kind == "argmax" and "ArgMax" or "ArgMin"
            local raw = { name = output.name .. "_raw" }
            if axis == nil then
                local flat = { name = output.name .. "_flat" }
                emit("Reshape", { source, indices({ -1 }) }, flat)
                emit(opname, { flat }, raw, { { "axis", 0 }, { "keepdims", 0 } })
            else
                assert(type(axis) == "number", "ONNX " .. kind .. " axis must be a scalar axis")
                emit(opname, { source }, raw,
                    { { "axis", axis - 1 }, { "keepdims", keep and 1 or 0 } })
            end
            local shifted = { name = output.name .. "_shifted" }
            emit("Add", { raw, indices({ 1 }, {}, "int64") }, shifted)
            if output.dtype == "int64" then emit("Identity", { shifted }, output)
            else cast(shifted, output, output.dtype) end
        elseif kind == "all" or kind == "any" then
            local source, axis, keep = arg(1), args[2], args[3]
            local flag, numeric, reduced = { name = output.name .. "_flag" },
                { name = output.name .. "_numeric" }, { name = output.name .. "_reduced" }
            cast(source, flag, "bool")
            cast(flag, numeric, "int64")
            local inputs = { numeric }
            if axis ~= nil then inputs[2] = indices(zero_based(type(axis) == "table" and axis or { axis })) end
            emit(kind == "all" and "ReduceMin" or "ReduceMax", inputs, reduced,
                { { "keepdims", keep and 1 or 0 },
                    { "noop_with_empty_axes", type(axis) == "table" and #axis == 0 and 1 or 0 } })
            cast(reduced, output, "bool")
        elseif kind == "attention_causal_mask" then
            local anchor = tensor.empty({ 0 }, "cpu", "float32")
            emit("Identity", { initializer(causal_mask(anchor, args[2], args[3], args[4])) }, output)
        elseif kind == "attention_document_mask" then
            local ids = arg(1)
            assert(ids.dtype == "int32" or ids.dtype == "int64",
                "ONNX attention_document_mask requires int32 or int64 document IDs")
            local rank = #ids.shape
            local ids2 = ids
            if rank == 1 then
                local reshaped = { name = output.name .. "_ids" }
                emit("Reshape", { ids, indices({ 1, ids.shape[1] }, { 2 }, "int64") }, reshaped)
                ids2 = reshaped
            end
            local query_ids, key_ids = { name = output.name .. "_query_ids" }, { name = output.name .. "_key_ids" }
            emit("Unsqueeze", { ids2, indices({ 2 }) }, query_ids)
            emit("Unsqueeze", { ids2, indices({ 1 }) }, key_ids)
            local zero = indices({ 0 }, {}, ids.dtype)
            local query_zero, key_zero = { name = output.name .. "_query_zero" }, { name = output.name .. "_key_zero" }
            local query_nonzero, key_nonzero = { name = output.name .. "_query_nonzero" },
                { name = output.name .. "_key_nonzero" }
            emit("Equal", { query_ids, zero }, query_zero)
            emit("Equal", { key_ids, zero }, key_zero)
            emit("Not", { query_zero }, query_nonzero)
            emit("Not", { key_zero }, key_nonzero)
            local same, both, allowed = { name = output.name .. "_same" }, { name = output.name .. "_both" },
                { name = output.name .. "_allowed" }
            emit("Equal", { query_ids, key_ids }, same)
            emit("And", { query_nonzero, key_nonzero }, both)
            emit("And", { same, both }, allowed)
            if args[2] == true then
                local values = {}
                local time = ids.shape[rank]
                for row = 1, time do
                    for column = 1, time do values[#values + 1] = column <= row and 1 or 0 end
                end
                local causal_info = initializer(tensor.new_indices(values, { 1, time, time }, { dtype = "int64" }))
                local causal_bool = { name = output.name .. "_causal" }
                cast(causal_info, causal_bool, "bool")
                local causal_allowed = { name = output.name .. "_causal_allowed" }
                emit("And", { allowed, causal_bool }, causal_allowed)
                allowed = causal_allowed
            end
            local blocked = { name = output.name .. "_blocked" }
            emit("Not", { allowed }, blocked)
            local mask = { name = output.name .. "_mask" }
            cast(blocked, mask, output.dtype)
            if rank == 1 then
                emit("Reshape", { mask, indices(output.shape, { #output.shape }, "int64") }, output)
            else
                emit("Identity", { mask }, output)
            end
        elseif kind == "attention_position_mask" then
            local positions = arg(1)
            assert(positions.dtype == "int32" or positions.dtype == "int64",
                "ONNX attention_position_mask requires int32 or int64 positions")
            local queries, offset, window, sinks = args[2], args[3], args[4], args[5]
            local position_values = { name = output.name .. "_positions" }
            cast(positions, position_values, output.dtype)
            local keys = { name = output.name .. "_keys" }
            emit("Reshape", { position_values, indices({ 1, positions.shape[1] }, { 2 }, "int64") }, keys)
            local query_values = {}
            for row = 1, queries do query_values[row] = offset + row end
            local query_rows = initializer(tensor.new(query_values, { queries, 1 }, { dtype = output.dtype }))
            local query_view = { name = output.name .. "_query_view" }
            emit("Reshape", { query_rows, indices({ queries, 1 }, { 2 }, "int64") }, query_view)
            local causal, earliest = { name = output.name .. "_causal" }, { name = output.name .. "_earliest" }
            local before, lower = { name = output.name .. "_before" }, { name = output.name .. "_lower" }
            emit("LessOrEqual", { keys, query_view }, causal)
            emit("Sub", { query_view, scalar(window - 1, output.dtype) }, earliest)
            emit("LessOrEqual", { earliest, keys }, lower)
            local allowed = lower
            if sinks > 0 then
                local sink_mask, combined = { name = output.name .. "_sink" }, { name = output.name .. "_combined" }
                emit("LessOrEqual", { keys, scalar(sinks, output.dtype) }, sink_mask)
                emit("Or", { lower, sink_mask }, combined)
                allowed = combined
            end
            local final_allowed = { name = output.name .. "_allowed" }
            emit("And", { causal, allowed }, final_allowed)
            cast(final_allowed, output, output.dtype)
        elseif kind == "attention_scope_mask" then
            local queries, keys, offset, window, sinks = args[2], args[3], args[4], args[5], args[6]
            local values = {}
            for row = 1, queries do
                local last = row + offset
                local earliest = last - window + 1
                for column = 1, keys do
                    local allowed = column <= last and (column >= earliest or (sinks > 0 and column <= sinks))
                    values[#values + 1] = allowed and 1 or 0
                end
            end
            emit("Identity", { initializer(tensor.new(values, { queries, keys }, { dtype = "float32" })) }, output)
        elseif kind == "slice" then
            local source, axis = arg(1), args[2]
            emit("Slice", { source, indices({ (args[3] or 1) - 1 }), indices({ args[4] or source.shape[axis] }),
                indices({ axis - 1 }), indices({ args[5] or 1 }) }, output)
        elseif kind == "pad" then
            local source, widths = arg(1), args[2]
            local rank = #source.shape
            local pads = {}
            for axis = 1, rank do pads[#pads + 1] = widths[2 * axis - 1] end
            for axis = 1, rank do pads[#pads + 1] = widths[2 * axis] end
            local fill = tensor.full({}, args[3] == nil and 0 or args[3], { dtype = source.dtype })
            emit("Pad", { source, indices(pads, { 2 * rank }, "int64"), initializer(fill) }, output)
        elseif kind == "cumsum" then
            local source = arg(1, output.dtype)
            assert(source.dtype == "float32" or source.dtype == "float64"
                or source.dtype == "int32" or source.dtype == "int64",
                "ONNX cumsum requires float32, float64, int32, or int64 tensors")
            local axis = args[2]
            local reverse = args[3] and 1 or 0
            emit("CumSum", { source, indices({ axis - 1 }, {}, "int64") }, output,
                { { "exclusive", 0 }, { "reverse", reverse } })
        elseif kind == "concat" then
            local inputs, arity = {}, node.count - 3
            for i = 1, arity do
                inputs[i] = arg(i)
                assert(inputs[i].dtype == output.dtype, "ONNX concat requires matching input and output dtypes")
            end
            emit("Concat", inputs, output, { { "axis", args[arity + 1] - 1 } })
        elseif reduction[kind] then
            local source, axis, keep = math_arg(1, output.dtype), args[2], args[3]
            local inputs = { source }
            if axis ~= nil then inputs[2] = indices(zero_based(type(axis) == "table" and axis or { axis })) end
            assert(output.dtype == "float32" or output.dtype == "float64"
                or output.dtype == "float16" or output.dtype == "bfloat16",
                "ONNX reductions require floating-point output")
            emit(reduction[kind], inputs, output, { { "keepdims", keep and 1 or 0 },
                { "noop_with_empty_axes", type(axis) == "table" and #axis == 0 and 1 or 0 } })
        elseif kind == "softmax" then
            local source = math_arg(1, output.dtype)
            if #source.shape == 0 then
                local centered = { name = output.name .. "_centered" }
                emit("Sub", { source, source }, centered)
                emit("Exp", { centered }, output)
            else
                emit("Softmax", { source }, output, { { "axis", (args[2] or #source.shape) - 1 } })
            end
        else
            error("ONNX export does not support Snowmoon op " .. kind, 0)
        end
    end

    for i, node in ipairs(graph.nodes) do
        local output = info("_snowmoon_value" .. i, node.shape, node.dtype)
        translate(node, output)
        values[graph.inputs + i] = output
    end
    for i, ref in ipairs(graph.outputs) do
        local value = values[ref]
        local output = info(output_names[i], value.shape, value.dtype)
        emit("Identity", { value }, output)
        model.outputs[i] = output
    end
    return model
end

return function(path, fn, examples, options)
    capture.require_eager("exporting ONNX")
    replay.reject("exporting ONNX")
    assert(precision.get("autocast") == "float32" and precision.get("matmul") == "float32",
        "ONNX export requires the default FP32 precision policy")
    assert(type(path) == "string" and path:lower():match("%.onnx$"), "ONNX export path must end in .onnx")
    local mt = getmetatable(fn)
    assert(type(fn) == "function" or (type(mt) == "table" and type(mt.__call) == "function"),
        "ONNX export expects a forward function or callable module")
    local arity = layout.dense_length(examples, "ONNX example inputs", tensor.state)
    assert(arity > 0, "ONNX export requires at least one input")
    local seen = {}
    for i = 1, arity do
        local input = examples[i]
        local state = tensor.state(input)
        assert(state and not state.buffer.symbolic, "ONNX export expects concrete example tensors")
        assert(not seen[input], "ONNX example inputs must use distinct tensor objects")
        seen[input] = true
    end
    assert(options == nil or type(options) == "table", "expected ONNX export options")
    options = options or {}
    for key, value in pairs(options) do
        assert(key == "input_names" or key == "output_names" or (key == "overwrite" and type(value) == "boolean"),
            "invalid ONNX export option: " .. tostring(key))
    end
    local destination = files.destination(path)
    if not options.overwrite then files.require_new(destination) end
    local forward = type(fn) == "function" and fn or function(...) return fn(...) end
    local graph = trace(forward, examples, true, "ONNX export")
    local write = proto.prepare(lower(graph, examples, options))
    files.atomic_write(destination, write, options.overwrite == true, true)
end
