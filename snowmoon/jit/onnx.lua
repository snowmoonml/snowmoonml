-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local causal_mask = require("snowmoon.ops.composites.causal_mask")
local files = require("snowmoon.core.checkpoint_file")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local proto = require("snowmoon.jit.onnx_proto")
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
        model.nodes[#model.nodes + 1] = { op = op, inputs = names, output = output.name, attributes = attributes }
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
        if unary[kind] then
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
        elseif kind == "fmax" or kind == "fmin" then
            local left, right = math_arg(1, output.dtype), math_arg(2, output.dtype)
            local left_nan, right_nan = { name = output.name .. "_left_nan" }, { name = output.name .. "_right_nan" }
            emit("IsNaN", { left }, left_nan)
            emit("IsNaN", { right }, right_nan)
            local full = { name = output.name .. "_full" }
            emit(kind == "fmax" and "Max" or "Min", { left, right }, full)
            local pick_right = { name = output.name .. "_pick_right" }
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
        elseif kind == "stack_axis" then
            emit("Unsqueeze", { arg(1), indices({ args[2] - 1 }) }, output)
        elseif kind == "select" then
            emit("Gather", { arg(1), indices({ args[3] - 1 }, {}) }, output, { { "axis", args[2] - 1 } })
        elseif kind == "gather" or kind == "embedding_lookup" then
            local source, index = arg(1), arg(2)
            assert(kind ~= "embedding_lookup" or not args[3], "ONNX export does not support zero-padding embedding lookup")
            local positions = { name = output.name .. "_positions" }
            emit("Sub", { index, indices({ 1 }, {}, index.dtype) }, positions)
            local op = kind == "gather" and "GatherElements" or "Gather"
            emit(op, { source, positions }, output, { { "axis", kind == "gather" and args[3] - 1 or 0 } })
        elseif kind == "attention_causal_mask" then
            local anchor = tensor.empty({ 0 }, "cpu", "float32")
            emit("Identity", { initializer(causal_mask(anchor, args[2], args[3], args[4])) }, output)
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
