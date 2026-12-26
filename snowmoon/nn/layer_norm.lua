-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cuda_layer_norm = require("snowmoon.backend.cuda.layer_norm")
local Module = require("snowmoon.nn.module")
local binding = require("snowmoon.nn.parameter_binding")
local capture = require("snowmoon.core.capture")
local normalize = require("snowmoon.ops.composites.layer_norm")
local layout = require("snowmoon.core.layout")
local policy = require("snowmoon.autograd.remat_policy")
local precision = require("snowmoon.core.precision")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")
local fields = { epsilon = true, device = true, dtype = true, weight = true, bias = true, affine = true }

local function forward_impl(self, input)
    local shape = input:shape()
    local axis, width = #shape, self._width
    assert(shape[axis] == width, "LayerNorm expects its width on the last axis")
    local format = input:dtype()
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "LayerNorm input must be float32, float64, or bfloat16")
    local weight, bias = self.weight, self.bias
    if weight ~= nil and weight:dtype() == "bfloat16" then weight = weight:cast("float32") end
    if bias ~= nil and bias:dtype() == "bfloat16" then bias = bias:cast("float32") end
    local cuda = input:device() == "cuda"
    local flatten = axis > 2 and cuda and layout.is_contiguous(tensor.state(input))
    if flatten then
        -- Each row normalizes independently. The view lets CUDA use its matrix kernels.
        input, axis = input:reshape({ input:numel() / width, width }), 2
    end
    local recording = cuda and not capture.current() and tape.recording()
    local single_use = recording and tape.graph().single_use == true
    local select_replay = recording and tape.requires_grad(input) and policy.select
    local selected_recompute = false
    if select_replay and width > 128 then
        selected_recompute = select_replay("layer_norm", input:numel() * 4) == true
    end
    local recompute = single_use or selected_recompute
    if cuda and bias ~= nil
        and (input:dtype() == "float32" or input:dtype() == "bfloat16") and input:numel() > 0
        and axis <= 2 and width <= cuda_layer_norm.max_width
        and layout.is_contiguous(tensor.state(input))
        and layout.is_contiguous(tensor.state(weight))
        and layout.is_contiguous(tensor.state(bias))
        and tensor.state(weight).buffer.dtype == "float32"
        and tensor.state(bias).buffer.dtype == "float32"
        and not recompute
        and not capture.current() and not replay.current()
        and not registry.forward_active() and not registry.higher_order() then
        local tracked = registry.tracked(input) or registry.tracked(weight) or registry.tracked(bias)
        local operation
        if input:dtype() == "bfloat16" then
            operation = tracked and "layer_norm_affine_bf16_cuda_rows" or "layer_norm_affine_bf16_rows"
        else
            operation = tracked and "layer_norm_affine_cuda_rows" or "layer_norm_affine_rows"
        end
        local output = registry.call(operation, input, weight, bias, self._epsilon)
        if flatten then output = output:reshape(shape) end
        return output
    end
    if cuda and weight ~= nil and bias == nil
        and (input:dtype() == "float32" or input:dtype() == "bfloat16") and input:numel() > 0
        and axis <= 2 and width <= cuda_layer_norm.max_width
        and layout.is_contiguous(tensor.state(input))
        and layout.is_contiguous(tensor.state(weight))
        and tensor.state(weight).buffer.dtype == "float32"
        and not capture.current() and not replay.current()
        and not registry.forward_active() and not registry.higher_order() then
        local tracked = registry.tracked(input) or registry.tracked(weight)
        local operation
        if input:dtype() == "bfloat16" then
            if recompute then
                operation = nil
            else
                operation = tracked and "layer_norm_weighted_bf16_cuda_rows" or "layer_norm_weighted_bf16_rows"
            end
        elseif recompute then
            operation = "layer_norm_weighted_recompute_cuda_rows"
        else
            operation = tracked and "layer_norm_weighted_cuda_rows" or nil
        end
        if operation then
            local output = registry.call(operation, input, weight, self._epsilon)
            if flatten then output = output:reshape(shape) end
            return output
        end
    end
    local narrow = format == "bfloat16"
    if narrow then input = input:cast("float32") end
    if input:device() == "cpu" and bias ~= nil and input:dtype() == "float32"
        and input:numel() > 0 and width > 0 and layout.is_contiguous(tensor.state(input))
        and layout.is_contiguous(tensor.state(weight))
        and layout.is_contiguous(tensor.state(bias))
        and tensor.state(weight).buffer.dtype == "float32"
        and tensor.state(bias).buffer.dtype == "float32"
        and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() then
        local output = registry.call("layer_norm_affine_cpu_rows", input, weight, bias, self._epsilon)
        return narrow and output:cast("bfloat16") or output
    end
    if input:device() == "cpu" and weight ~= nil and bias == nil and input:dtype() == "float32"
        and input:numel() > 0 and width > 0 and layout.is_contiguous(tensor.state(input))
        and layout.is_contiguous(tensor.state(weight))
        and tensor.state(weight).buffer.dtype == "float32"
        and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() then
        local output = registry.call("layer_norm_weighted_cpu_rows", input, weight, self._epsilon)
        return narrow and output:cast("bfloat16") or output
    end
    local output = normalize(input, axis, width, self._epsilon, recompute, nil)
    if weight then output = output * weight end
    if bias then output = output + bias end
    if flatten then output = output:reshape(shape) end
    return narrow and output:cast("bfloat16") or output
end

local function forward(self, input)
    local output = forward_impl(self, input)
    local storage = precision.activation_storage(input:device(), input:dtype(),
        capture.current() ~= nil or replay.current() ~= nil
        or registry.higher_order() or registry.forward_active())
    return storage and output:cast(storage) or output
end

return function(width, epsilon, device, use_bias)
    assert(type(width) == "number" and width >= 1 and width % 1 == 0, "LayerNorm width must be a positive integer")
    local gain, bias, format, affine = nil, nil, nil, true
    local shape = { width }
    if type(epsilon) == "table" then
        assert(device == nil and use_bias == nil, "LayerNorm options cannot be combined with positional arguments")
        local options = epsilon
        binding.options(options, fields, "LayerNorm")
        assert(options.affine == nil or type(options.affine) == "boolean", "LayerNorm affine must be a boolean")
        if options.affine == false then
            assert(options.weight == nil and (options.bias == nil or options.bias == false),
                "LayerNorm affine=false cannot combine with weight or bias")
            affine = false
        end
        device = binding.device(options.device, options.weight, options.bias)
        epsilon, use_bias = options.epsilon, options.bias
        local supplied_weight, supplied_bias = tensor.state(options.weight), tensor.state(options.bias)
        format = options.dtype
        if format == nil then
            local supplied = supplied_weight or supplied_bias
            format = supplied and supplied.buffer.dtype or "float32"
        end
        assert(format == "float32" or format == "float64" or format == "bfloat16",
            "LayerNorm dtype must be float32, float64, or bfloat16")
        if options.weight ~= nil then
            gain = binding.tensor(options.weight, shape, device, format, "LayerNorm weight")
        end
        if use_bias ~= nil and type(use_bias) ~= "boolean" then
            bias = binding.tensor(use_bias, shape, device, format, "LayerNorm bias")
        end
    else
        format = "float32"
    end
    epsilon = epsilon == nil and 1e-5 or epsilon
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < math.huge, "LayerNorm epsilon must be positive and finite")
    if affine then
        local options = { device = device, dtype = format }
        gain = gain or tape.require_grad(tensor.full(shape, 1, options), true)
        if not bias and use_bias ~= false then
            bias = tape.require_grad(tensor.full(shape, 0, options), true)
        end
    end
    local layer = Module(forward)
    if gain then layer:register_parameter("weight", gain) end
    if bias then layer:register_parameter("bias", bias) end
    layer._width, layer._epsilon = width, epsilon
    return layer
end
