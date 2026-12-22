-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.quantized_linear")
local dtype = require("snowmoon.core.dtype")
local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local geometry = require("snowmoon.ops.primitives.quantized_linear")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")
local binding = require("snowmoon.nn.parameter_binding")
local Module = require("snowmoon.nn.module")

local fields = { bits = true, group_size = true, device = true, bias = true }
local quantized = {}

local function host(value)
    return value:device() == "cpu" and value or value:to("cpu")
end

local function options_for(features, outputs, options, source)
    if options == nil then options = {} end
    binding.options(options, fields, "QuantizedLinear")
    local bits = options.bits
    if bits == nil then bits = 8 end
    local plan = geometry(features, outputs, bits, options.group_size)
    local bias = options.bias
    assert(bias == nil or type(bias) == "boolean" or tensor.state(bias),
        "QuantizedLinear bias must be a boolean or tensor")
    local target = binding.device(options.device, source, bias)
    return plan, target, bias
end

local function new_module(plan, packed, scales, bias)
    local descriptor = { 1, plan.bits, plan.features, plan.outputs, plan.group_size }
    local model = Module(function(self, input)
        assert(not (tape.tracks(input) or registry.forward_active()), "QuantizedLinear is for inference")
        local state = assert(tensor.state(input), "QuantizedLinear expects an input tensor")
        assert(state.shape[#state.shape] == plan.features, "QuantizedLinear input features do not match")
        if dtype.is_narrow_float(state.buffer.dtype) then input = input:cast("float32") end
        local result = registry.call("quantized_linear", input, self.packed_weight, self.scales, plan.bits, plan.group_size)
        return self.bias and result + self.bias or result
    end)
    model:register_buffer("packed_weight", packed):register_buffer("scales", scales)
        :register_buffer("format", tensor.new_indices(descriptor))
    if bias then model:register_buffer("bias", bias) end

    model._validate_state = function(saved, prefix)
        local actual = saved[prefix .. "format"]:to_table()
        for index, expected in ipairs(descriptor) do
            assert(actual[index] == expected, "incompatible quantized Linear format: " .. prefix .. "format")
        end
        local factors = saved[prefix .. "scales"]
        assert(factors:isfinite():all():get() and factors:min():get() >= 0,
            "quantized Linear scales must be finite and non-negative: " .. prefix .. "scales")
    end

    function model:dequantize_weight()
        capture.require_eager("dequantizing Linear weights")
        local result = tensor.empty({ plan.outputs, plan.features }, "cpu", "float32")
        cpu.unpack(tensor.state(result), tensor.state(host(self.packed_weight)), tensor.state(host(self.scales)), plan)
        return self.packed_weight:device() == "cpu" and result or result:to("cuda")
    end

    function model:packed_weight_bytes()
        return 4 * (self.packed_weight:numel() + self.scales:numel())
    end
    return model
end

local function make_bias(value, outputs, target)
    if not value then return end
    if value == true then return tensor.full({ outputs }, 0, { device = target }) end
    assert(value:dtype() == "float32" and layout.same_shape(value:shape(), { outputs }),
        "QuantizedLinear bias must be float32 with one value per output")
    return value:to(target)
end

function quantized.new(features, outputs, options)
    capture.require_eager("creating a quantized Linear")
    local plan, target, bias = options_for(features, outputs, options)
    local weights = tensor.full({ outputs, plan.words }, 0, { device = target, dtype = "int32" })
    local scales = tensor.full({ outputs, plan.groups }, 0, { device = target })
    return new_module(plan, weights, scales, tape.no_grad(make_bias, bias, outputs, target))
end

local function pack(weight, plan, target, bias)
    weight = host(weight)
    if weight:dtype() ~= "float32" then weight = weight:cast("float32") end
    local packed = tensor.empty({ plan.outputs, plan.words }, "cpu", "int32")
    local scales = tensor.empty({ plan.outputs, plan.groups }, "cpu", "float32")
    cpu.pack(tensor.state(weight), tensor.state(packed), tensor.state(scales), plan)
    if target ~= "cpu" then packed, scales = packed:to(target), scales:to(target) end
    return new_module(plan, packed, scales, make_bias(bias, plan.outputs, target))
end

function quantized.from_weight(weight, options)
    capture.require_eager("quantizing Linear weights")
    local state = assert(tensor.state(weight), "quantize_linear expects a weight tensor")
    local format = state.buffer.dtype
    assert(#state.shape == 2 and (format == "float32" or dtype.is_narrow_float(format)),
        "quantize_linear expects a float32, float16, or bfloat16 weight matrix")
    local plan, target, bias = options_for(state.shape[2], state.shape[1], options, weight)
    return tape.no_grad(pack, weight, plan, target, bias)
end

return quantized
