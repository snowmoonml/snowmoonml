-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local Module = require("snowmoon.nn.module")
local binding = require("snowmoon.nn.parameter_binding")
local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")
local activations = require("snowmoon.ops.composites.activations")
local gelu = require("snowmoon.ops.composites.gelu")
local silu = require("snowmoon.ops.primitives.silu")
local softmax = require("snowmoon.nn.softmax")
local tape = require("snowmoon.autograd.tape")
local transforms = require("snowmoon.ops.composites.transforms")
local logsumexp = require("snowmoon.ops.composites.logsumexp").apply

local pad = require("snowmoon.ops.primitives.pad")
local activation = {}

local function storage_cast(output, state, format)
    if format ~= "float32" then return output end
    local output_state = tensor.state(output)
    if not output_state or output_state.buffer.dtype ~= "float32" then return output end
    local storage = precision.activation_storage(state.buffer.device, "float32",
        capture.current() ~= nil or replay.current() ~= nil
        or registry.higher_order() or registry.forward_active())
    return storage and output:cast(storage) or output
end

local function sigmoid_wide(wide)
    local negative = registry.call("neg", wide)
    local absolute = registry.call("abs", wide)
    local tail = registry.call("exp", registry.call("neg", absolute))
    local denominator = registry.call("add", 1, tail)
    return registry.call("where", registry.call("lt", wide, 0),
        registry.call("div", tail, denominator), registry.call("div", 1, denominator))
end

local function tanh_wide(wide)
    local absolute = registry.call("abs", wide)
    local decay = registry.call("exp", registry.call("mul", absolute, -2))
    local magnitude = registry.call("div", registry.call("sub", 1, decay),
        registry.call("add", 1, decay))
    return registry.call("where", registry.call("lt", wide, 0),
        registry.call("neg", magnitude), magnitude)
end

local function lrn_settings(options, require_size)
    if options == nil then options = {} end
    assert(type(options) == "table", "LocalResponseNorm options must be a table")
    for key in pairs(options) do
        assert(key == "size" or key == "alpha" or key == "beta" or key == "k",
            "unknown LocalResponseNorm option: " .. tostring(key))
    end
    local size = options.size
    if require_size then
        assert(type(size) == "number" and size >= 1 and size < 2^53 and size % 1 == 0,
            "LocalResponseNorm size must be a positive exact integer")
    end
    local alpha = options.alpha == nil and 1e-4 or options.alpha
    local beta = options.beta == nil and 0.75 or options.beta
    local k = options.k == nil and 1 or options.k
    assert(type(alpha) == "number" and alpha >= 0 and alpha < math.huge,
        "LocalResponseNorm alpha must be finite and non-negative")
    assert(type(beta) == "number" and beta >= 0 and beta < math.huge,
        "LocalResponseNorm beta must be finite and non-negative")
    assert(type(k) == "number" and k > 0 and k < math.huge,
        "LocalResponseNorm k must be positive and finite")
    return size, alpha, beta, k
end

function activation.local_response_norm(input, options)
    local state = tensor.state(input)
    assert(state, "local_response_norm expects a tensor")
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "local_response_norm supports float32, float64, and bfloat16 tensors")
    local rank = #state.shape
    assert(rank >= 1, "local_response_norm expects at least one axis")
    local size, alpha, beta, k = lrn_settings(options, true)
    assert(state.shape[rank] >= 1, "local_response_norm requires a nonempty final channel axis")
    local narrow = format == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local square = value * value
    local start = -math.floor(size / 2)
    local stop = math.floor((size - 1) / 2)
    local before, after = math.max(0, -start), math.max(0, stop)
    local widths = {}
    for axis = 1, rank do widths[axis] = { 0, 0 } end
    widths[rank] = { before, after }
    local padded = pad(square, widths)
    local channels = state.shape[rank]
    local total
    for offset = start, stop do
        local first = 1 + offset + before
        local part = padded:slice(rank, first, first + channels - 1)
        total = total and total + part or part
    end
    local denominator = k + (alpha / size) * total
    local scale = registry.call("pow", denominator, -beta)
    local output = value * scale
    if narrow then return output:cast("bfloat16") end
    return storage_cast(output, state, format)
end

function activation.LocalResponseNorm(size, options)
    assert(type(size) == "number" and size >= 1 and size < 2^53 and size % 1 == 0,
        "LocalResponseNorm size must be a positive exact integer")
    if options == nil then options = {} end
    local settings = {}
    for key, value in pairs(options) do settings[key] = value end
    settings.size = size
    local normal = lrn_settings(settings, true)
    local layer = Module(function(_, input) return activation.local_response_norm(input, settings) end)
    layer.size, layer.alpha, layer.beta, layer.k = size, select(2, lrn_settings(settings, true)),
        select(3, lrn_settings(settings, true)), select(4, lrn_settings(settings, true))
    return layer
end

local function finite(value, name)
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
        name .. " must be a finite number")
    return value
end

local function relu_forward(_, input)
    return activations.relu(input)
end

local function leaky_relu_forward(self, input)
    return activations.leaky_relu(input, self.negative_slope)
end

local function elu_forward(self, input)
    return activations.elu(input, self.alpha)
end

local function selu_forward(_, input)
    return activations.selu(input)
end

local function gelu_forward(self, input)
    return gelu(input, self.approximate)
end

local function silu_forward(_, input)
    return silu(input)
end

local function sigmoid_forward(_, input)
    return activations.sigmoid(input)
end

local function tanh_forward(_, input)
    return activations.tanh(input)
end

local function softmax_forward(self, input)
    return softmax.softmax(input, self.axis)
end

local function log_softmax_forward(self, input)
    return softmax.log_softmax(input, self.axis)
end

local function axis_option(axis)
    if axis == nil then return nil end
    assert(type(axis) == "number" and axis == axis and axis ~= 0
        and math.abs(axis) < 2^53 and axis % 1 == 0,
        "Softmax axis must be a positive integer")
    return axis
end

activation.relu = activations.relu
activation.leaky_relu = activations.leaky_relu
activation.elu = activations.elu
activation.selu = activations.selu
activation.sigmoid = activations.sigmoid
activation.tanh = activations.tanh

function activation.swiglu(gate, up)
    local gate_state, up_state = tensor.state(gate), tensor.state(up)
    local input_device = gate_state and gate_state.buffer.device
    local native = gate_state and up_state
        and (input_device == "cuda" or input_device == "cpu")
        and gate_state.buffer.dtype == up_state.buffer.dtype
        and (gate_state.buffer.dtype == "float32"
            or (gate_state.buffer.dtype == "bfloat16"
                and (input_device == "cpu"
                    or precision.get("activations") == "bfloat16")))
    if native and gate_state.buffer.device == up_state.buffer.device
        and layout.same_shape(gate_state.shape, up_state.shape)
        and layout.is_contiguous(gate_state) and layout.is_contiguous(up_state)
        and gate_state.count > 0 and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() then
        return storage_cast(registry.call("swiglu", gate, up), gate_state, gate_state.buffer.dtype)
    end
    if gate_state and up_state and gate_state.buffer.dtype == "bfloat16"
        and up_state.buffer.dtype == "bfloat16" then
        return activation.swiglu(gate:cast("float32"), up:cast("float32")):cast("bfloat16")
    end
    local output = gate * sigmoid_wide(gate) * up
    if gate_state then return storage_cast(output, gate_state, gate_state.buffer.dtype) end
    return output
end

local function typed(input, name, operation)
    local state = tensor.state(input)
    assert(state, name .. " expects a tensor")
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16" or format == "float16",
        name .. " expects a floating-point tensor")
    if format == "float32" or format == "float64" then
        return storage_cast(operation(input), state, format)
    end
    local wide = input:cast("float32")
    return operation(wide):cast(format)
end

function activation.softplus(input)
    return typed(input, "softplus", function(wide)
        return registry.call("softplus", wide)
    end)
end

function activation.log_sigmoid(input)
    return typed(input, "log_sigmoid", function(wide)
        return registry.call("neg", registry.call("softplus", registry.call("neg", wide)))
    end)
end

function activation.hardtanh(input, min_val, max_val)
    local low = min_val == nil and -1 or finite(min_val, "hardtanh min_val")
    local high = max_val == nil and 1 or finite(max_val, "hardtanh max_val")
    assert(low <= high, "hardtanh min_val cannot exceed max_val")
    return typed(input, "hardtanh", function(wide) return transforms.clamp(wide, low, high) end)
end

function activation.hardswish(input)
    return typed(input, "hardswish", function(wide)
        local shifted = registry.call("add", wide, 3)
        local clamped = transforms.clamp(shifted, 0, 6)
        return registry.call("mul", wide, registry.call("mul", clamped, 1 / 6))
    end)
end

function activation.mish(input)
    return typed(input, "mish", function(wide)
        local positive = registry.call("softplus", wide)
        local decay = registry.call("exp", registry.call("mul", positive, -2))
        local tanh_positive = registry.call("div", registry.call("sub", 1, decay),
            registry.call("add", 1, decay))
        return registry.call("mul", wide, tanh_positive)
    end)
end

function activation.prelu(input, weight)
    local input_state, weight_state = tensor.state(input), tensor.state(weight)
    assert(input_state, "prelu expects an input tensor")
    assert(weight_state, "prelu expects a weight tensor")
    local format = input_state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "prelu input must be float32, float64, or bfloat16")
    assert(weight_state.buffer.dtype == format and weight_state.buffer.device == input_state.buffer.device,
        "prelu weight must match input dtype and device")
    local count = weight_state.count
    assert(count == 1 or (weight_state.shape[1] == count and input_state.shape[#input_state.shape] == count),
        "prelu weight must be scalar or match the input final dimension")
    local function compute(x, w)
        local slope = w
        if count == 1 then
            slope = w:reshape({})
        else
            local shape = {}
            for _ = 1, #input_state.shape - 1 do shape[#shape + 1] = 1 end
            shape[#shape + 1] = count
            slope = w:reshape(shape)
        end
        local negative = registry.call("le", 0, x)
        return registry.call("where", negative, x, registry.call("mul", x, slope))
    end
    if format == "bfloat16" then
        return compute(input:cast("float32"), weight:cast("float32")):cast("bfloat16")
    end
    return storage_cast(compute(input, weight), input_state, format)
end

function activation.softsign(input)
    return typed(input, "softsign", function(wide)
        local magnitude = registry.call("abs", wide)
        return registry.call("div", wide, registry.call("add", magnitude, 1))
    end)
end

function activation.tanhshrink(input)
    return typed(input, "tanhshrink", function(wide)
        return registry.call("sub", wide, tanh_wide(wide))
    end)
end

function activation.hardsigmoid(input)
    return typed(input, "hardsigmoid", function(wide)
        local scaled = registry.call("add", registry.call("mul", wide, 1 / 6), 0.5)
        return transforms.clamp(scaled, 0, 1)
    end)
end

function activation.glu(input, axis)
    local state = tensor.state(input)
    assert(state, "glu expects a tensor")
    local rank = #state.shape
    if axis == nil then axis = rank end
    layout.index(axis, rank, "glu axis")
    local extent = state.shape[axis]
    assert(extent >= 2 and extent % 2 == 0, "glu dimension must be even and at least 2")
    local half = extent / 2
    return typed(input, "glu", function(wide)
        local first = wide:slice(axis, 1, half)
        local second = wide:slice(axis, half + 1, extent)
        return registry.call("mul", first, sigmoid_wide(second))
    end)
end

function activation.threshold(input, threshold, value)
    local point = finite(threshold, "threshold threshold")
    local replacement = finite(value, "threshold value")
    return typed(input, "threshold", function(wide)
        local keep = registry.call("lt", point, wide)
        return registry.call("where", keep, wide, replacement)
    end)
end

function activation.softshrink(input, lambd)
    local amount = lambd == nil and 0.5 or finite(lambd, "softshrink lambd")
    assert(amount >= 0, "softshrink lambd must be non-negative")
    return typed(input, "softshrink", function(wide)
        local positive = registry.call("lt", amount, wide)
        local negative = registry.call("lt", wide, -amount)
        local upper = registry.call("sub", wide, amount)
        local lower = registry.call("add", wide, amount)
        return registry.call("where", positive, upper,
            registry.call("where", negative, lower, 0))
    end)
end

function activation.celu(input, alpha)
    local scale = alpha == nil and 1 or finite(alpha, "celu alpha")
    assert(scale > 0, "celu alpha must be positive")
    return typed(input, "celu", function(wide)
        local negative = registry.call("lt", wide, 0)
        local safe = registry.call("where", negative, wide, 0)
        local exponential = registry.call("exp", registry.call("div", safe, scale))
        local curve = registry.call("mul", scale, registry.call("sub", exponential, 1))
        return registry.call("where", negative, curve, wide)
    end)
end

function activation.relu6(input)
    return typed(input, "relu6", function(wide)
        return transforms.clamp(wide, 0, 6)
    end)
end

function activation.hardshrink(input, lambd)
    local amount = lambd == nil and 0.5 or finite(lambd, "hardshrink lambd")
    assert(amount >= 0, "hardshrink lambd must be non-negative")
    return typed(input, "hardshrink", function(wide)
        local magnitude = registry.call("abs", wide)
        local keep = registry.call("lt", amount, magnitude)
        return registry.call("where", keep, wide, 0)
    end)
end

function activation.softmin(input, axis)
    axis = axis_option(axis)
    return typed(input, "softmin", function(wide)
        return softmax.softmax(registry.call("neg", wide), axis)
    end)
end

function activation.ReLU()
    return Module(relu_forward)
end

function activation.LeakyReLU(negative_slope)
    local slope = negative_slope == nil and 0.01 or finite(negative_slope, "LeakyReLU negative_slope")
    local layer = Module(leaky_relu_forward)
    layer.negative_slope = slope
    return layer
end

function activation.ELU(alpha)
    alpha = alpha == nil and 1 or finite(alpha, "ELU alpha")
    local layer = Module(elu_forward)
    layer.alpha = alpha
    return layer
end

function activation.SELU()
    return Module(selu_forward)
end

function activation.GELU(approximate)
    if approximate == nil then approximate = "tanh" end
    assert(approximate == "tanh" or approximate == "none", "GELU approximate must be 'tanh' or 'none'")
    local layer = Module(gelu_forward)
    layer.approximate = approximate
    return layer
end

function activation.SiLU()
    return Module(silu_forward)
end

function activation.Sigmoid()
    return Module(sigmoid_forward)
end

function activation.Tanh()
    return Module(tanh_forward)
end

function activation.Softmax(axis)
    local layer = Module(softmax_forward)
    layer.axis = axis_option(axis)
    return layer
end

function activation.LogSoftmax(axis)
    local layer = Module(log_softmax_forward)
    layer.axis = axis_option(axis)
    return layer
end

function activation.Softmax2d()
    local layer = Module(function(_, input)
        local current = assert(tensor.state(input), "Softmax2d expects a tensor")
        assert(#current.shape >= 3, "Softmax2d expects {..., height, width, channels} input")
        return softmax.softmax(input, #current.shape)
    end)
    return layer
end

function activation.LogSoftmax2d()
    local layer = Module(function(_, input)
        local current = assert(tensor.state(input), "LogSoftmax2d expects a tensor")
        assert(#current.shape >= 3, "LogSoftmax2d expects {..., height, width, channels} input")
        return softmax.log_softmax(input, #current.shape)
    end)
    return layer
end

function activation.LogSumExp(axis)
    local resolved = axis_option(axis)
    local layer = Module(function(self, input) return logsumexp(input, self.axis) end)
    layer.axis = resolved
    return layer
end

function activation.Swish()
    return activation.SiLU()
end

function activation.SwiGLU()
    return Module(function(_, gate, up) return activation.swiglu(gate, up) end)
end

function activation.Softplus()
    return Module(function(_, input) return activation.softplus(input) end)
end

function activation.LogSigmoid()
    return Module(function(_, input) return activation.log_sigmoid(input) end)
end

function activation.Hardtanh(min_val, max_val)
    local low = min_val == nil and -1 or finite(min_val, "Hardtanh min_val")
    local high = max_val == nil and 1 or finite(max_val, "Hardtanh max_val")
    assert(low <= high, "Hardtanh min_val cannot exceed max_val")
    local layer = Module(function(_, input) return activation.hardtanh(input, low, high) end)
    layer.min_val, layer.max_val = low, high
    return layer
end

function activation.Hardswish()
    return Module(function(_, input) return activation.hardswish(input) end)
end

function activation.Mish()
    return Module(function(_, input) return activation.mish(input) end)
end

function activation.PReLU(options)
    if options == nil then options = {} end
    assert(type(options) == "table", "PReLU options must be a table")
    for key in pairs(options) do
        assert(key == "channels" or key == "init" or key == "device" or key == "dtype",
            "unknown PReLU option: " .. tostring(key))
    end
    local channels = options.channels == nil and 1 or options.channels
    assert(type(channels) == "number" and channels >= 1 and channels < 2^53 and channels % 1 == 0,
        "PReLU channels must be a positive integer")
    local init = options.init == nil and 0.25 or finite(options.init, "PReLU init")
    local format = options.dtype or "float32"
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "PReLU dtype must be float32, float64, or bfloat16")
    local device = binding.device(options.device)
    local weight = tape.require_grad(tensor.full({ channels }, init, { device = device, dtype = format }), true)
    local layer = Module(function(self, input) return activation.prelu(input, self.weight) end)
    layer:register_parameter("weight", weight)
    return layer
end

function activation.ReLU6()
    return Module(function(_, input) return activation.relu6(input) end)
end

function activation.Hardshrink(lambd)
    local amount = lambd == nil and 0.5 or finite(lambd, "Hardshrink lambd")
    assert(amount >= 0, "Hardshrink lambd must be non-negative")
    local layer = Module(function(_, input) return activation.hardshrink(input, amount) end)
    layer.lambd = amount
    return layer
end

function activation.Softsign()
    return Module(function(_, input) return activation.softsign(input) end)
end

function activation.Tanhshrink()
    return Module(function(_, input) return activation.tanhshrink(input) end)
end

function activation.Hardsigmoid()
    return Module(function(_, input) return activation.hardsigmoid(input) end)
end

function activation.GLU(axis)
    axis = axis_option(axis)
    local layer = Module(function(_, input) return activation.glu(input, axis) end)
    layer.axis = axis
    return layer
end

function activation.Threshold(threshold, value)
    local point = finite(threshold, "Threshold threshold")
    local replacement = finite(value, "Threshold value")
    local layer = Module(function(_, input) return activation.threshold(input, point, replacement) end)
    layer.threshold, layer.value = point, replacement
    return layer
end

function activation.Softshrink(lambd)
    local amount = lambd == nil and 0.5 or finite(lambd, "Softshrink lambd")
    assert(amount >= 0, "Softshrink lambd must be non-negative")
    local layer = Module(function(_, input) return activation.softshrink(input, amount) end)
    layer.lambd = amount
    return layer
end

function activation.CELU(alpha)
    local scale = alpha == nil and 1 or finite(alpha, "CELU alpha")
    assert(scale > 0, "CELU alpha must be positive")
    local layer = Module(function(_, input) return activation.celu(input, scale) end)
    layer.alpha = scale
    return layer
end

function activation.Softmin(axis)
    local resolved = axis_option(axis)
    local layer = Module(function(_, input) return activation.softmin(input, resolved) end)
    layer.axis = resolved
    return layer
end

return activation
