-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local remat = require("snowmoon.autograd.remat")
local remat_policy = require("snowmoon.autograd.remat_policy")
local tape = require("snowmoon.autograd.tape")
local normalize = require("snowmoon.ops.composites.layer_norm")
local tensor = require("snowmoon.core.tensor")
local spatial = require("snowmoon.nn.spatial")
local op = require("snowmoon.ops.registry").call
local Conv1d = require("snowmoon.nn.conv1d")
local Conv2d = require("snowmoon.nn.conv2d")
local Conv3d = require("snowmoon.nn.conv3d")
local conv_transpose = require("snowmoon.nn.conv_transpose")
local Embedding = require("snowmoon.nn.embedding").Embedding
local pool1d = require("snowmoon.nn.pool1d")
local pool2d = require("snowmoon.nn.pool2d")
local pool3d = require("snowmoon.nn.pool3d")
local resize2d = require("snowmoon.nn.resize2d")

local functional = {}

local function finite(value, label)
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
        label .. " must be a finite number")
    return value
end

local function positive_integer(value, label)
    assert(type(value) == "number" and value >= 1 and value < 2^53 and value % 1 == 0,
        label .. " must be a positive exact integer")
    return value
end

local function storage_cast(output, input)
    local storage = precision.activation_storage(input:device(), input:dtype(),
        capture.current() ~= nil or replay.current() ~= nil
        or registry.higher_order() or registry.forward_active())
    return storage and output:cast(storage) or output
end

function functional.linear(input, weight, bias)
    local input_state, weight_state = tensor.state(input), tensor.state(weight)
    assert(input_state, "linear expects an input tensor")
    assert(weight_state, "linear expects a weight tensor")
    assert(#weight_state.shape == 2, "linear weight must have shape {out_features, in_features}")
    assert(input_state.shape[#input_state.shape] == weight_state.shape[2],
        "linear input final dimension must match weight in_features")
    assert(weight_state.buffer.device == input_state.buffer.device,
        "linear input and weight must share a device")
    local bias_state = bias ~= nil and tensor.state(bias) or nil
    if bias ~= nil then
        assert(bias_state, "linear bias must be a tensor")
        assert(#bias_state.shape == 1 and bias_state.shape[1] == weight_state.shape[1],
            "linear bias shape must match weight out_features")
        assert(bias_state.buffer.device == input_state.buffer.device,
            "linear bias must be on the input device")
    end
    local input_format, weight_format = input_state.buffer.dtype, weight_state.buffer.dtype
    assert((input_format == "float32" or input_format == "float64" or input_format == "bfloat16")
        and (weight_format == "float32" or weight_format == "float64" or weight_format == "bfloat16"),
        "linear supports float32, float64, and bfloat16 tensors")
    local input_bf16 = input_format == "bfloat16"
    local weight_bf16 = weight_format == "bfloat16"
    if input_format == "float64" or weight_format == "float64" then
        assert(input_format == "float64" and weight_format == "float64"
            and (bias == nil or bias_state.buffer.dtype == "float64"),
            "linear float64 inputs must share dtype")
    end
    local wide_input = input
    local wide_weight = weight
    local wide_bias = bias
    if input_bf16 or weight_bf16 or input_format == "bfloat16" then
        wide_input = input_bf16 and input:cast("float32") or input
        wide_weight = weight_bf16 and weight:cast("float32") or weight
        if input_format == "float32" and weight_bf16 then wide_input = input end
        if wide_bias ~= nil and bias_state.buffer.dtype == "bfloat16" then wide_bias = bias:cast("float32") end
    end
    if wide_input:dtype() ~= wide_weight:dtype() then
        if wide_input:dtype() == "bfloat16" then wide_input = wide_input:cast("float32") end
        if wide_weight:dtype() == "bfloat16" then wide_weight = wide_weight:cast("float32") end
    end
    local output = wide_input:matmul(wide_weight:transpose(1, 2))
    if wide_bias then output = output + wide_bias end
    if input_bf16 then output = output:cast("bfloat16") end
    return output
end

local function normalize_shape(value)
    if type(value) == "number" then value = { value } end
    local label = "layer_norm normalized_shape"
    assert(type(value) == "table", label .. " must be a positive integer or a dense shape array")
    local shape, width = {}, 1
    for key, extent in pairs(value) do
        assert(type(key) == "number" and key >= 1 and key <= #value and key % 1 == 0,
            label .. " must be a dense shape array")
        assert(type(extent) == "number" and extent >= 1 and extent < 2^53 and extent % 1 == 0,
            label .. " entries must be positive exact integers")
        shape[key] = extent
        width = width * extent
    end
    assert(#shape > 0 and width < 2^51, label .. " must be nonempty")
    return shape, width
end

function functional.layer_norm(input, options)
    local state = assert(tensor.state(input), "layer_norm expects an input tensor")
    local rank = #state.shape
    assert(rank >= 1, "layer_norm expects a tensor with at least one axis")
    if options == nil then options = {} end
    assert(type(options) == "table", "layer_norm options must be a table")
    for key in pairs(options) do
        assert(key == "normalized_shape" or key == "weight" or key == "bias" or key == "epsilon",
            "unknown layer_norm option: " .. tostring(key))
    end
    local normalized = options.normalized_shape
    if normalized == nil then normalized = { state.shape[rank] } end
    local shape, width = normalize_shape(normalized)
    local first = rank - #shape + 1
    assert(first >= 1, "layer_norm normalized_shape must match trailing input dimensions")
    for axis, extent in ipairs(shape) do
        assert(state.shape[first + axis - 1] == extent,
            "layer_norm normalized_shape must match trailing input dimensions")
    end
    local epsilon = options.epsilon == nil and 1e-5 or finite(options.epsilon, "layer_norm epsilon")
    assert(epsilon > 0, "layer_norm epsilon must be positive")
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "layer_norm input must be float32, float64, or bfloat16")
    local narrow = format == "bfloat16"
    local wide = narrow and input:cast("float32") or input
    local function parameter(value, label)
        if value == nil then return nil end
        local state_value = assert(tensor.state(value), "layer_norm " .. label .. " must be a tensor")
        assert(layout.same_shape(state_value.shape, shape),
            "layer_norm " .. label .. " shape must match normalized_shape")
        assert(state_value.buffer.device == state.buffer.device,
            "layer_norm " .. label .. " must be on the input device")
        assert(state_value.buffer.dtype == format or (narrow and state_value.buffer.dtype == "bfloat16"),
            "layer_norm " .. label .. " dtype must match input dtype")
        if narrow and state_value.buffer.dtype == "bfloat16" then return value:cast("float32") end
        return value
    end
    local weight, bias = parameter(options.weight, "weight"), parameter(options.bias, "bias")
    local rows = wide:reshape({ wide:numel() / width, width })
    local output = normalize(rows, 2, width, epsilon):reshape(state.shape)
    if weight then output = output * weight end
    if bias then output = output + bias end
    if narrow then return output:cast("bfloat16") end
    local storage = precision.activation_storage(state.buffer.device, format,
        capture.current() ~= nil or replay.current() ~= nil
        or registry.higher_order() or registry.forward_active())
    return storage and output:cast(storage) or output
end

local function convolution(functional_name, Module, rank)
    return function(input, weight, bias, options)
        local weight_state = assert(tensor.state(weight), functional_name .. " expects a weight tensor")
        assert(#weight_state.shape == rank + 2, functional_name .. " weight has invalid rank")
        local out_channels = positive_integer(weight_state.shape[1], functional_name .. " weight")
        local kernel = {}
        local in_channels = 1
        for axis = 2, #weight_state.shape do
            local extent = positive_integer(weight_state.shape[axis], functional_name .. " weight")
            if axis < #weight_state.shape then
                kernel[#kernel + 1] = extent
            else
                in_channels = extent
            end
        end
        assert(in_channels >= 1, functional_name .. " weight in_channels must be positive")
        if options == nil then options = {} end
        assert(type(options) == "table", functional_name .. " options must be a table")
        for key in pairs(options) do
            assert(key == "stride" or key == "padding" or key == "dilation" or key == "groups",
                "unknown " .. functional_name .. " option: " .. tostring(key))
        end
        local groups = options.groups == nil and 1 or positive_integer(options.groups, functional_name .. " groups")
        local total_in = in_channels * groups
        local settings = {
            stride = options.stride, padding = options.padding, dilation = options.dilation,
            groups = groups, weight = weight, bias = bias == nil and false or bias,
        }
        local layer
        if rank == 1 then
            layer = Conv1d(total_in, out_channels, kernel[1], settings)
        else
            layer = Module(total_in, out_channels, kernel, settings)
        end
        return layer(input)
    end
end

functional.conv1d = convolution("conv1d", Conv1d, 1)
functional.conv2d = convolution("conv2d", Conv2d, 2)
functional.conv3d = convolution("conv3d", Conv3d, 3)

local function transposed_convolution(functional_name, Module, rank)
    return function(input, weight, bias, options)
        local weight_state = assert(tensor.state(weight), functional_name .. " expects a weight tensor")
        assert(#weight_state.shape == rank + 2, functional_name .. " weight has invalid rank")
        local in_channels = positive_integer(weight_state.shape[1], functional_name .. " weight")
        local kernel = {}
        for axis = 2, #weight_state.shape - 1 do
            kernel[#kernel + 1] = positive_integer(weight_state.shape[axis], functional_name .. " weight")
        end
        local out_group = positive_integer(weight_state.shape[#weight_state.shape], functional_name .. " weight")
        if options == nil then options = {} end
        assert(type(options) == "table", functional_name .. " options must be a table")
        for key in pairs(options) do
            assert(key == "stride" or key == "padding" or key == "output_padding" or key == "dilation"
                or key == "groups", "unknown " .. functional_name .. " option: " .. tostring(key))
        end
        local groups = options.groups == nil and 1 or positive_integer(options.groups, functional_name .. " groups")
        local out_channels = out_group * groups
        local settings = {
            stride = options.stride, padding = options.padding, output_padding = options.output_padding,
            dilation = options.dilation, groups = groups, weight = weight,
            bias = bias == nil and false or bias,
        }
        local layer
        if rank == 1 then
            layer = Module(in_channels, out_channels, kernel[1], settings)
        else
            layer = Module(in_channels, out_channels, kernel, settings)
        end
        return layer(input)
    end
end

functional.conv_transpose1d = transposed_convolution("conv_transpose1d", conv_transpose.ConvTranspose1d, 1)
functional.conv_transpose2d = transposed_convolution("conv_transpose2d", conv_transpose.ConvTranspose2d, 2)
functional.conv_transpose3d = transposed_convolution("conv_transpose3d", conv_transpose.ConvTranspose3d, 3)

local function fold_options(options, name, rank)
    assert(options == nil or type(options) == "table", "expected " .. name .. " options table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "stride" or key == "padding" or key == "dilation",
            "unknown " .. name .. " option: " .. tostring(key))
    end
    local stride = options.stride == nil and 1 or options.stride
    local padding = options.padding == nil and 0 or options.padding
    local dilation = options.dilation == nil and 1 or options.dilation
    if rank == 1 then
        assert(spatial.integer(stride, 1), name .. " stride must be a positive exact integer")
        assert(spatial.integer(padding, 0), name .. " padding must be a non-negative exact integer")
        assert(spatial.integer(dilation, 1), name .. " dilation must be a positive exact integer")
        return stride, padding, dilation
    elseif rank == 2 then
        local sh, sw = spatial.pair(stride, 1, name .. " stride")
        local ph, pw = spatial.pair(padding, 0, name .. " padding")
        local dh, dw = spatial.pair(dilation, 1, name .. " dilation")
        return { sh, sw }, { ph, pw }, { dh, dw }
    end
    local st = spatial.triple(stride, 1, name .. " stride")
    local pa = spatial.triple(padding, 0, name .. " padding")
    local di = spatial.triple(dilation, 1, name .. " dilation")
    return st, pa, di
end

function functional.unfold1d(input, kernel_size, options)
    assert(spatial.integer(kernel_size, 1), "Unfold1d kernel size must be a positive exact integer")
    local stride, padding, dilation = fold_options(options, "Unfold1d", 1)
    local state = assert(tensor.state(input), "Unfold1d expects a tensor")
    assert(#state.shape == 3, "Unfold1d expects a rank-3 input {batch, time, channels}")
    return op("unfold1d", input, kernel_size, stride, padding, dilation)
end

function functional.fold1d(input, output_size, kernel_size, options)
    assert(spatial.integer(output_size, 1), "Fold1d output size must be a positive exact integer")
    assert(spatial.integer(kernel_size, 1), "Fold1d kernel size must be a positive exact integer")
    local stride, padding, dilation = fold_options(options, "Fold1d", 1)
    local state = assert(tensor.state(input), "Fold1d expects a tensor")
    assert(#state.shape == 4, "Fold1d expects rank-4 unfolded patches")
    assert(state.shape[3] == kernel_size, "Fold1d patch kernel shape does not match the configured kernel size")
    local patches = input:contiguous():reshape({ state.shape[1], 1, state.shape[2], 1, state.shape[3], state.shape[4] })
    local folded = op("fold2d", patches, 1, output_size, 1, stride, 0, padding, 1, dilation)
    return folded:select(2, 1)
end

function functional.unfold2d(input, kernel_size, options)
    local kernel_h, kernel_w = spatial.pair(kernel_size, 1, "Unfold2d kernel size")
    local stride, padding, dilation = fold_options(options, "Unfold2d", 2)
    local state = assert(tensor.state(input), "Unfold2d expects a tensor")
    assert(#state.shape == 4, "Unfold2d expects a rank-4 input {batch, height, width, channels}")
    return op("unfold2d", input, kernel_h, kernel_w, stride[1], stride[2], padding[1], padding[2],
        dilation[1], dilation[2])
end

function functional.fold2d(input, output_size, kernel_size, options)
    local output_h, output_w = spatial.pair(output_size, 1, "Fold2d output size")
    local kernel_h, kernel_w = spatial.pair(kernel_size, 1, "Fold2d kernel size")
    local stride, padding, dilation = fold_options(options, "Fold2d", 2)
    local state = assert(tensor.state(input), "Fold2d expects a tensor")
    assert(#state.shape == 6, "Fold2d expects rank-6 unfolded patches")
    assert(state.shape[4] == kernel_h and state.shape[5] == kernel_w,
        "Fold2d patch kernel shape does not match the configured kernel size")
    return op("fold2d", input, output_h, output_w, stride[1], stride[2], padding[1], padding[2],
        dilation[1], dilation[2])
end

function functional.unfold3d(input, kernel_size, options)
    local kernel = spatial.triple(kernel_size, 1, "Unfold3d kernel size")
    local stride, padding, dilation = fold_options(options, "Unfold3d", 3)
    local state = assert(tensor.state(input), "Unfold3d expects a tensor")
    assert(#state.shape == 5, "Unfold3d expects a rank-5 input {batch, depth, height, width, channels}")
    return op("unfold3d", input, kernel, stride, padding, dilation)
end

function functional.fold3d(input, output_size, kernel_size, options)
    local output = spatial.triple(output_size, 1, "Fold3d output size")
    local kernel = spatial.triple(kernel_size, 1, "Fold3d kernel size")
    local stride, padding, dilation = fold_options(options, "Fold3d", 3)
    local state = assert(tensor.state(input), "Fold3d expects a tensor")
    assert(#state.shape == 8, "Fold3d expects rank-8 unfolded patches")
    assert(state.shape[5] == kernel[1] and state.shape[6] == kernel[2] and state.shape[7] == kernel[3],
        "Fold3d patch kernel shape does not match the configured kernel size")
    local shape = { state.shape[1], output[1], output[2], output[3], state.shape[8] }
    return op("fold3d", input, shape, stride, padding, dilation)
end
functional.unfold = functional.unfold2d
functional.fold = functional.fold2d

local padding_module = require("snowmoon.nn.padding")
local padding_primitive = require("snowmoon.ops.primitives.pad")
function functional.pad(input, padding, options)
    if type(padding) ~= "table" or type(padding[1]) ~= "number" then
        if options ~= nil then
            assert(type(options) == "table", "expected pad options table")
            for key in pairs(options) do assert(key == "value", "unknown pad option: " .. tostring(key)) end
        end
        return padding_primitive(input, padding, options)
    end
    local state = assert(tensor.state(input), "pad expects an input tensor")
    if options == nil then options = {} end
    assert(type(options) == "table", "expected pad options table")
    for key in pairs(options) do assert(key == "mode" or key == "value", "unknown pad option: " .. tostring(key)) end
    local mode = options.mode == nil and "constant" or options.mode
    assert(mode == "constant" or mode == "reflect" or mode == "replicate" or mode == "circular",
        "pad mode must be 'constant', 'reflect', 'replicate', or 'circular'")
    local count = 0
    for key, value in pairs(padding) do
        assert(type(key) == "number" and key >= 1 and key <= #padding and key % 1 == 0
            and type(value) == "number", "pad flat padding must be a dense numeric array")
        count = count + 1
    end
    assert(count == #padding and count > 0 and count % 2 == 0,
        "pad flat padding must be a dense array with an even positive number of entries")
    for index = 1, count do
        local value = padding[index]
        assert(value >= 0 and value < 2^53 and value % 1 == 0,
            "pad flat padding entries must be non-negative exact integers")
    end
    local pairs_count = count / 2
    local rank = #state.shape
    local max_pairs = rank >= 2 and rank - 1 or 1
    assert(pairs_count <= max_pairs, "pad flat padding exceeds the tensor's spatial dimensions")
    if mode ~= "constant" then
        assert(pairs_count <= 3, "pad mode only supports flat padding of 2, 4, or 6 entries")
        assert(options.value == nil, "pad value is only valid in constant mode")
        local prefix = mode == "reflect" and "ReflectionPad" or (mode == "replicate" and "ReplicationPad" or "CircularPad")
        return padding_module[prefix .. pairs_count .. "d"](padding)(input)
    end
    local widths = {}
    for axis = 1, rank do widths[axis] = { 0, 0 } end
    for index = 1, pairs_count do
        local axis = rank >= 2 and (rank - index) or 1
        widths[axis] = { padding[2 * index - 1], padding[2 * index] }
    end
    local forwarded = {}
    if options.value ~= nil then forwarded.value = options.value end
    return padding_primitive(input, widths, forwarded)
end
function functional.circular_pad1d(input, padding)
    return padding_module.CircularPad1d(padding)(input)
end
function functional.circular_pad2d(input, padding)
    return padding_module.CircularPad2d(padding)(input)
end
function functional.circular_pad3d(input, padding)
    return padding_module.CircularPad3d(padding)(input)
end

function functional.embedding(input, weight, options)
    local weight_state = assert(tensor.state(weight), "embedding expects a weight tensor")
    assert(#weight_state.shape == 2, "embedding weight must have shape {num_embeddings, embedding_dim}")
    local classes = positive_integer(weight_state.shape[1], "embedding weight")
    local width = positive_integer(weight_state.shape[2], "embedding weight")
    if options == nil then options = {} end
    assert(type(options) == "table", "embedding options must be a table")
    for key in pairs(options) do
        assert(key == "padding_index", "unknown embedding option: " .. tostring(key))
    end
    assert(options.padding_index == nil or options.padding_index == 0,
        "embedding padding_index must be 0")
    local input_state = assert(tensor.state(input), "embedding expects an input tensor")
    assert(input_state.buffer.dtype == "int32" or input_state.buffer.dtype == "int64",
        "embedding indices must be int32 or int64")
    assert(input_state.buffer.device == weight_state.buffer.device,
        "embedding input and weight must share a device")
    local format = weight_state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "embedding weight must be float32 or bfloat16 or float64")
    local zero_padding = options.padding_index == 0
    local result
    if format == "bfloat16" then
        result = zero_padding
            and op("embedding_lookup", weight:cast("float32"), input, true)
            or op("embedding_lookup", weight:cast("float32"), input)
        result = result:cast("bfloat16")
    elseif zero_padding then
        result = op("embedding_lookup", weight, input, true)
    else
        result = op("embedding_lookup", weight, input)
    end
    return storage_cast(result, weight)
end

function functional.bilinear(input1, input2, weight, bias)
    local first_state = assert(tensor.state(input1), "bilinear expects input1 and input2 tensors")
    local second_state = assert(tensor.state(input2), "bilinear expects input1 and input2 tensors")
    local weight_state = assert(tensor.state(weight), "bilinear expects a weight tensor")
    assert(#weight_state.shape == 3, "bilinear weight must have shape {out_features, in1_features, in2_features}")
    local out_features = positive_integer(weight_state.shape[1], "bilinear weight")
    local in1 = positive_integer(weight_state.shape[2], "bilinear weight")
    local in2 = positive_integer(weight_state.shape[3], "bilinear weight")
    assert(#first_state.shape >= 1 and #second_state.shape >= 1,
        "bilinear inputs must have at least one dimension")
    assert(#first_state.shape == #second_state.shape,
        "bilinear inputs must have matching ranks")
    assert(first_state.shape[#first_state.shape] == in1 and second_state.shape[#second_state.shape] == in2,
        "bilinear input final dimensions must match weight in_features")
    local rank = #first_state.shape
    local leading = {}
    local rows = 1
    for axis = 1, rank - 1 do
        assert(first_state.shape[axis] == second_state.shape[axis],
            "bilinear inputs must have matching leading shapes")
        leading[axis] = first_state.shape[axis]
        rows = rows * first_state.shape[axis]
    end
    assert(first_state.buffer.device == second_state.buffer.device
        and first_state.buffer.device == weight_state.buffer.device,
        "bilinear inputs and weight must share a device")
    local bias_state = bias ~= nil and tensor.state(bias) or nil
    if bias ~= nil then
        assert(bias_state, "bilinear bias must be a tensor")
        assert(#bias_state.shape == 1 and bias_state.shape[1] == out_features,
            "bilinear bias shape must match weight out_features")
        assert(bias_state.buffer.device == first_state.buffer.device,
            "bilinear bias must be on the input device")
    end
    local tensors = { first_state, second_state, weight_state }
    if bias_state then tensors[#tensors + 1] = bias_state end
    for _, current in ipairs(tensors) do
        local format = current.buffer.dtype
        assert(format == "float32" or format == "float64" or format == "bfloat16",
            "bilinear supports float32, float64, and bfloat16 tensors")
    end
    local has_float64 = false
    for _, current in ipairs(tensors) do
        if current.buffer.dtype == "float64" then has_float64 = true end
    end
    if has_float64 then
        for _, current in ipairs(tensors) do
            assert(current.buffer.dtype == "float64", "bilinear float64 operands must share dtype")
        end
    end
    local narrow_output = first_state.buffer.dtype == "bfloat16"
    local function wide(value, state)
        if state and state.buffer.dtype == "bfloat16" then return value:cast("float32") end
        return value
    end
    local left = wide(input1, first_state):contiguous():reshape({ rows, in1 })
    local right = wide(input2, second_state):contiguous():reshape({ rows, in2 })
    local kernel = wide(weight, weight_state)
    local wide_bias = wide(bias, bias_state)
    local result = require("snowmoon.ops.composites.einsum")("ri,oij,rj->ro", left, kernel, right)
    if wide_bias then result = result + wide_bias end
    local output_shape = {}
    for axis = 1, #leading do output_shape[axis] = leading[axis] end
    output_shape[#output_shape + 1] = out_features
    result = result:contiguous():reshape(output_shape)
    if narrow_output then result = result:cast("bfloat16") end
    return storage_cast(result, input1)
end

local function normalize_values(input, axis, p, epsilon)
    local state = assert(tensor.state(input), "normalize expects an input tensor")
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "normalize supports float32, float64, and bfloat16 tensors")
    local narrow = format == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local norm
    if p == math.huge then
        norm = value:abs():max(axis, true)
    elseif p == 2 then
        norm = (value * value):sum(axis, true):sqrt()
    else
        norm = op("pow", value:abs(), p):sum(axis, true)
        norm = p == 1 and norm or op("pow", norm, 1 / p)
    end
    local safe = op("where", norm:lt(epsilon), epsilon, norm)
    local output = value / safe
    if narrow then output = output:cast("bfloat16") end
    return storage_cast(output, input)
end

function functional.normalize(input, options)
    local state = assert(tensor.state(input), "normalize expects an input tensor")
    local rank = #state.shape
    assert(rank >= 1, "normalize expects a tensor with at least one axis")
    if options == nil then options = {} end
    assert(type(options) == "table", "normalize options must be a table")
    for key in pairs(options) do
        assert(key == "axis" or key == "p" or key == "epsilon",
            "unknown normalize option: " .. tostring(key))
    end
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "normalize supports float32, float64, and bfloat16 tensors")
    local axis = options.axis == nil and rank or options.axis
    assert(type(axis) == "number" and axis % 1 == 0 and math.abs(axis) < 2^53,
        "normalize axis must be an exact integer")
    if axis < 0 then axis = rank + axis + 1 end
    assert(axis >= 1 and axis <= rank, "normalize axis is out of range")
    local p = options.p == nil and 2 or options.p
    assert(type(p) == "number" and (p == math.huge or (p > 0 and p < math.huge)),
        "normalize p must be positive or math.huge")
    local epsilon = options.epsilon == nil and 1e-12 or options.epsilon
    assert(type(epsilon) == "number" and epsilon >= 0 and epsilon < math.huge,
        "normalize epsilon must be finite and non-negative")
    if state.buffer.device == "cuda" and state.count > 0
        and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active()
        and tape.recording() and tape.requires_grad(input) then
        local bytes = state.count * dtype.resolve(state.buffer.dtype).bytes
        if remat_policy.select("normalize", bytes) then
            local wrapped = remat.wrap(function(input_value)
                return normalize_values(input_value, axis, p, epsilon)
            end)
            return wrapped(input)
        end
    end
    return normalize_values(input, axis, p, epsilon)
end

function functional.max_pool1d(input, kernel, options)
    return pool1d.MaxPool1d(kernel, options)(input)
end

function functional.avg_pool1d(input, kernel, options)
    return pool1d.AvgPool1d(kernel, options)(input)
end

function functional.adaptive_max_pool1d(input, output_size)
    return pool1d.AdaptiveMaxPool1d(output_size)(input)
end

function functional.adaptive_avg_pool1d(input, output_size)
    return pool1d.AdaptiveAvgPool1d(output_size)(input)
end

function functional.max_pool2d(input, kernel, options)
    return pool2d.MaxPool2d(kernel, options)(input)
end

function functional.avg_pool2d(input, kernel, options)
    return pool2d.AvgPool2d(kernel, options)(input)
end

function functional.adaptive_max_pool2d(input, output_size)
    return pool3d.AdaptiveMaxPool2d(output_size)(input)
end

function functional.adaptive_avg_pool2d(input, output_size)
    return pool3d.AdaptiveAvgPool2d(output_size)(input)
end

function functional.max_pool3d(input, kernel, options)
    return pool3d.MaxPool3d(kernel, options)(input)
end

function functional.avg_pool3d(input, kernel, options)
    return pool3d.AvgPool3d(kernel, options)(input)
end

function functional.adaptive_max_pool3d(input, output_size)
    return pool3d.AdaptiveMaxPool3d(output_size)(input)
end

function functional.adaptive_avg_pool3d(input, output_size)
    return pool3d.AdaptiveAvgPool3d(output_size)(input)
end
local lp_pool_module = require("snowmoon.nn.lp_pool")
functional.lp_pool1d = lp_pool_module.lp_pool1d
functional.lp_pool2d = lp_pool_module.lp_pool2d
functional.lp_pool3d = lp_pool_module.lp_pool3d

function functional.interpolate(input, size, options)
    return resize2d(input, size, options)
end

functional.upsample = functional.interpolate

local activation_module = require("snowmoon.nn.activation")
for _, name in ipairs({
    "relu", "leaky_relu", "elu", "selu", "sigmoid", "tanh", "swiglu", "softplus",
    "log_sigmoid", "hardtanh", "hardswish", "mish", "prelu", "softsign", "tanhshrink",
    "hardsigmoid", "glu", "threshold", "softshrink", "celu", "relu6", "hardshrink",
    "softmin", "local_response_norm",
}) do
    functional[name] = activation_module[name]
end
functional.gelu = require("snowmoon.ops.composites.gelu")
functional.silu = require("snowmoon.ops.primitives.silu")
functional.swish = functional.silu
local softmax_module = require("snowmoon.nn.softmax")
functional.softmax = softmax_module.softmax
functional.log_softmax = softmax_module.log_softmax
local regression_loss = require("snowmoon.nn.regression_loss")
local loss_functions = {
    cross_entropy = require("snowmoon.ops.composites.cross_entropy"),
    binary_cross_entropy_with_logits = require("snowmoon.nn.binary_cross_entropy"),
    mse_loss = regression_loss.mse_loss, l1_loss = regression_loss.l1_loss,
    huber_loss = regression_loss.huber_loss, smooth_l1_loss = regression_loss.smooth_l1_loss,
    margin_ranking_loss = regression_loss.margin_ranking_loss,
    soft_margin_loss = regression_loss.soft_margin_loss,
    hinge_embedding_loss = regression_loss.hinge_embedding_loss,
    poisson_nll_loss = regression_loss.poisson_nll_loss,
    gaussian_nll_loss = regression_loss.gaussian_nll_loss,
    multilabel_soft_margin_loss = regression_loss.multilabel_soft_margin_loss,
    binary_cross_entropy = regression_loss.binary_cross_entropy,
    hinge_loss = regression_loss.hinge_loss,
    nll_loss = require("snowmoon.nn.nll_loss").nll_loss,
    kl_div = require("snowmoon.nn.kl_div"),
    ctc_loss = require("snowmoon.ops.composites.ctc"),
    dropout = require("snowmoon.ops.composites.dropout"),
}
for name, handler in pairs(loss_functions) do functional[name] = handler end

local embedding_module = require("snowmoon.nn.embedding")
local movement_module = require("snowmoon.ops.composites.movement")
local linear_extra_module = require("snowmoon.ops.composites.linear_extra")
local similarity_module = require("snowmoon.nn.similarity")
local triplet_module = require("snowmoon.nn.triplet")
local multi_margin_module = require("snowmoon.nn.multi_margin")
local pixel_module = require("snowmoon.nn.pixel")
local attention_module = require("snowmoon.nn.scaled_dot_product_attention")
function functional.embedding_bag(weight, ids, offsets, options)
    return embedding_module.apply_bag(weight, ids, offsets, options)
end
functional.cosine_similarity = similarity_module.cosine_similarity
functional.cosine_embedding_loss = similarity_module.cosine_embedding_loss
functional.pairwise_distance = similarity_module.pairwise_distance
functional.pdist = similarity_module.pdist
local alpha_dropout_module = require("snowmoon.nn.alpha_dropout")
functional.alpha_dropout = alpha_dropout_module.alpha_dropout
functional.feature_alpha_dropout = alpha_dropout_module.feature_alpha_dropout
functional.triplet_margin_loss = triplet_module.triplet_margin_loss
functional.triplet_margin_with_distance_loss = triplet_module.triplet_margin_with_distance_loss
functional.multi_margin_loss = multi_margin_module.multi_margin_loss
function functional.scaled_dot_product_attention(query, key, value, options)
    return attention_module.run(query, key, value, options)
end
function functional.pixel_shuffle(input, upscale_factor)
    return pixel_module.pixel_shuffle(input, upscale_factor)
end
function functional.pixel_unshuffle(input, downscale_factor)
    return pixel_module.pixel_unshuffle(input, downscale_factor)
end
functional.one_hot = movement_module.one_hot
functional.cdist = linear_extra_module.cdist
functional.baddbmm = linear_extra_module.baddbmm
functional.addmm = linear_extra_module.addmm
functional.addmv = linear_extra_module.addmv
functional.addbmm = linear_extra_module.addbmm
functional.mm = linear_extra_module.mm
functional.mv = linear_extra_module.mv
functional.bmm = linear_extra_module.bmm
functional.inner = linear_extra_module.inner
functional.ger = linear_extra_module.ger
functional.addr = linear_extra_module.addr
functional.batch_norm = require("snowmoon.nn.batch_norm").batch_norm
local group_norm_module = require("snowmoon.nn.group_norm")
functional.group_norm = group_norm_module.group_norm
functional.instance_norm = group_norm_module.instance_norm
functional.rms_norm = require("snowmoon.nn.rms_norm").apply
functional.channel_shuffle = pixel_module.channel_shuffle
local dropout_nd_module = require("snowmoon.nn.dropout_nd")
local function functional_dropout_nd(name, input, probability, options)
    local layer = dropout_nd_module[name](probability, options)
    layer:train()
    return layer(input)
end
function functional.dropout1d(input, probability, options)
    return functional_dropout_nd("Dropout1d", input, probability, options)
end
function functional.dropout2d(input, probability, options)
    return functional_dropout_nd("Dropout2d", input, probability, options)
end
function functional.dropout3d(input, probability, options)
    return functional_dropout_nd("Dropout3d", input, probability, options)
end
functional.rrelu = require("snowmoon.nn.rrelu").rrelu
functional.resize2d = resize2d
local rope_module = require("snowmoon.nn.rope")
functional.rope = rope_module.apply
functional.rope_tables = rope_module.tables
local activation_linear = require("snowmoon.nn.activation_linear")
functional.gelu_linear = activation_linear.gelu
functional.relu_linear = activation_linear.relu
functional.silu_linear = activation_linear.silu
functional.ctc_decode = require("snowmoon.nn.ctc_decode")
functional.ctc_beam_decode = require("snowmoon.nn.ctc_beam_decode")
functional.quantize_linear = require("snowmoon.nn.quantized_linear").from_weight
local inplace_module = require("snowmoon.ops.composites.inplace")
functional.relu_ = inplace_module.relu_
functional.sigmoid_ = inplace_module.sigmoid_
functional.tanh_ = inplace_module.tanh_
functional.exp_ = inplace_module.exp_
functional.log_ = inplace_module.log_
functional.sqrt_ = inplace_module.sqrt_
functional.abs_ = inplace_module.abs_
functional.neg_ = inplace_module.neg_
local function unary_registry(name)
    return function(input) return op(name, input) end
end
functional.expm1 = unary_registry("expm1")
functional.log1p = unary_registry("log1p")
functional.exp2 = unary_registry("exp2")
functional.sinc = unary_registry("sinc")
functional.cbrt = unary_registry("cbrt")
functional.erf = unary_registry("erf")
functional.erfc = unary_registry("erfc")
local transforms_module = require("snowmoon.ops.composites.transforms")
functional.logaddexp = function(left, right) return op("logaddexp", left, right) end
functional.logaddexp2 = transforms_module.logaddexp2
functional.hypot = transforms_module.hypot
functional.copysign = transforms_module.copysign
functional.heaviside = transforms_module.heaviside
functional.xlogy = transforms_module.xlogy
functional.lerp = transforms_module.lerp
functional.logit = transforms_module.logit
for _, name in ipairs({ "sin", "cos", "tan", "asin", "acos", "atan",
    "sinh", "cosh", "asinh", "acosh", "atanh" }) do
    functional[name] = unary_registry(name)
end
functional.atan2 = function(left, right) return op("atan2", left, right) end
functional.reciprocal = transforms_module.reciprocal
functional.log2 = transforms_module.log2
functional.log10 = transforms_module.log10
functional.logcumsumexp = transforms_module.logcumsumexp
function functional.logsumexp(input, axis, keepdim)
    local state = assert(tensor.state(input), "logsumexp expects a tensor")
    if axis == nil and #state.shape == 1 then axis = 1 end
    return require("snowmoon.ops.composites.logsumexp").apply(input, axis, keepdim)
end

function functional.count_parameters(model, trainable)
    assert(type(model) == "table" and type(model.num_parameters) == "function",
        "count_parameters expects a module")
    return model:num_parameters(trainable)
end

function functional.gumbel_softmax(input, options)
    local state = assert(tensor.state(input), "gumbel_softmax expects an input tensor")
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "gumbel_softmax supports float32, float64, and bfloat16 tensors")
    if options == nil then options = {} end
    assert(type(options) == "table", "gumbel_softmax options must be a table")
    for key in pairs(options) do
        assert(key == "temperature" or key == "hard" or key == "axis"
            or key == "generator" or key == "key",
            "unknown gumbel_softmax option: " .. tostring(key))
    end
    local temperature = options.temperature == nil and 1 or options.temperature
    assert(type(temperature) == "number" and temperature == temperature
        and temperature > 0 and temperature < math.huge,
        "gumbel_softmax temperature must be a positive finite number")
    local hard = options.hard
    if hard == nil then hard = false end
    assert(type(hard) == "boolean", "gumbel_softmax hard must be a boolean")
    local rank = #state.shape
    assert(rank >= 1, "gumbel_softmax expects a tensor with at least one axis")
    local axis = options.axis == nil and rank or options.axis
    assert(type(axis) == "number" and axis == axis and math.abs(axis) < 2^53 and axis % 1 == 0,
        "gumbel_softmax axis must be an exact integer")
    if axis < 0 then axis = rank + axis + 1 end
    assert(axis >= 1 and axis <= rank, "gumbel_softmax axis is out of range")
    local classes = state.shape[axis]
    assert(classes > 0, "gumbel_softmax requires a non-empty class axis")
    assert(not (options.generator ~= nil and options.key ~= nil),
        "gumbel_softmax generator and key cannot be combined")
    local source = options.generator
    if source == nil then source = options.key end
    assert(source ~= nil, "gumbel_softmax requires a random generator or key")
    local uniform = require("snowmoon.ops.random").rand(state.shape, source, { device = state.buffer.device })
    local compute = format == "float64" and input or (format == "bfloat16" and input:cast("float32") or input)
    if format == "float64" then uniform = uniform:cast("float64") end
    local epsilon = format == "float64" and 1e-15 or 1e-7
    local bounded = uniform * (1 - 2 * epsilon) + epsilon
    local gumbel = op("neg", op("log", op("neg", op("log", bounded))))
    local scores = (compute + gumbel) / temperature
    local soft = softmax_module.softmax(scores, axis)
    local result = soft
    if hard then
        local chosen = op("argmax", scores, axis, false)
        local hot = movement_module.one_hot(chosen, classes, { dtype = format == "bfloat16" and "float32" or format })
        if rank > 1 then hot = movement_module.movedim(hot, rank, axis) end
        result = hot + (soft - soft:detach())
    end
    if format == "bfloat16" then result = result:cast("bfloat16") end
    return result
end

return functional
