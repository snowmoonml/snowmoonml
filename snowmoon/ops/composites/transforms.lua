-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local op = require("snowmoon.ops.registry").call
local capture = require("snowmoon.core.capture")
local comparisons = require("snowmoon.ops.composites.comparisons")
local dtype = require("snowmoon.core.dtype")
local tensor = require("snowmoon.core.tensor")
local joining = require("snowmoon.ops.primitives.concat")
local indexed = require("snowmoon.ops.primitives.indexed")
local nonzero = require("snowmoon.ops.primitives.nonzero")
local movement = require("snowmoon.ops.composites.movement")

local transforms = {}

local function tensor_input(value, name)
    assert(tensor.state(value), name .. " expects a tensor")
    return value
end

local function bound(value, name)
    if type(value) == "number" then
        assert(value == value, "clamp " .. name .. " must not be NaN")
        return value
    end
    assert(tensor.state(value), "clamp " .. name .. " must be a number or tensor")
    return value
end

function transforms.clamp(input, minimum, maximum)
    tensor_input(input, "clamp")
    assert(minimum ~= nil or maximum ~= nil, "clamp requires a minimum or maximum bound")
    if minimum ~= nil then minimum = bound(minimum, "minimum") end
    if maximum ~= nil then maximum = bound(maximum, "maximum") end
    if type(minimum) == "number" and type(maximum) == "number" then
        assert(minimum <= maximum, "clamp minimum cannot exceed maximum")
    end
    local narrow = tensor.state(input).buffer.dtype == "bfloat16"
    local result = narrow and input:cast("float32") or input
    if narrow then
        if tensor.state(minimum) ~= nil then minimum = minimum:cast("float32") end
        if tensor.state(maximum) ~= nil then maximum = maximum:cast("float32") end
    end
    if minimum ~= nil then
        if type(minimum) == "number" then
            result = op("where", op("le", result, minimum), minimum, result)
        else
            result = op("maximum", result, minimum)
        end
    end
    if maximum ~= nil then
        if type(maximum) == "number" then
            result = op("where", op("le", maximum, result), maximum, result)
        else
            result = op("minimum", result, maximum)
        end
    end
    return narrow and result:cast("bfloat16") or result
end

transforms.clip = transforms.clamp

function transforms.clamp_min(input, minimum)
    assert(minimum ~= nil, "clamp_min requires a minimum bound")
    return transforms.clamp(input, minimum, nil)
end

function transforms.clamp_max(input, maximum)
    assert(maximum ~= nil, "clamp_max requires a maximum bound")
    return transforms.clamp(input, nil, maximum)
end

transforms.clip_min = transforms.clamp_min
transforms.clip_max = transforms.clamp_max

function transforms.reciprocal(input)
    tensor_input(input, "reciprocal")
    return op("div", 1, input)
end

function transforms.log2(input)
    tensor_input(input, "log2")
    return op("div", op("log", input), math.log(2))
end

function transforms.log10(input)
    tensor_input(input, "log10")
    return op("div", op("log", input), math.log(10))
end

function transforms.masked_fill(input, mask, value)
    tensor_input(input, "masked_fill")
    local mask_state = assert(tensor.state(mask), "masked_fill expects a mask tensor")
    assert(mask_state.buffer.device == tensor.state(input).buffer.device,
        "masked_fill input and mask must share a device")
    local fill
    if type(value) == "number" then
        fill = tensor.full_like(input, value)
    else
        local fill_state = assert(tensor.state(value), "masked_fill value must be a number or tensor")
        assert(fill_state.buffer.device == tensor.state(input).buffer.device,
            "masked_fill input and value must share a device")
        fill = value
    end
    return op("where", mask, fill, input)
end

function transforms.masked_scatter(input, mask, source)
    tensor_input(input, "masked_scatter")
    local input_state = tensor.state(input)
    local mask_state = assert(tensor.state(mask), "masked_scatter expects a mask tensor")
    assert(mask_state.buffer.dtype == "bool", "masked_scatter mask must be a boolean tensor")
    assert(mask_state.buffer.device == input_state.buffer.device,
        "masked_scatter input and mask must share a device")
    local source_state = assert(tensor.state(source), "masked_scatter expects a source tensor")
    assert(source_state.buffer.device == input_state.buffer.device,
        "masked_scatter input and source must share a device")
    assert(source_state.buffer.dtype == input_state.buffer.dtype,
        "masked_scatter input and source must share dtype")
    local rank, mask_shape = #input_state.shape, mask_state.shape
    assert(#mask_shape <= rank, "masked_scatter mask rank exceeds input rank")
    local target_mask = mask
    if #mask_shape < rank then
        local padded = {}
        for dimension = 1, rank - #mask_shape do padded[#padded + 1] = 1 end
        for dimension = 1, #mask_shape do padded[#padded + 1] = mask_shape[dimension] end
        target_mask = mask:reshape(padded)
    end
    target_mask = target_mask:expand(input_state.shape)
    local record, transform = capture.current()
    if record then
        assert(transform == "ONNX export" or transform == "sm.vmap",
            "masked_scatter is unavailable inside " .. tostring(transform))
        local result = tensor.symbolic(input_state.shape, input_state.buffer.device, input_state.buffer.dtype)
        record("masked_scatter", result, nil, input, target_mask, source)
        return result
    end
    local mask_flat = target_mask:contiguous():reshape({ input_state.count })
    local coordinates = nonzero(mask_flat)
    local count = coordinates:shape()[1]
    if count == 0 then return input:clone() end
    assert(source_state.count >= count, "masked_scatter source does not have enough elements")
    local narrow = input_state.buffer.dtype == "bfloat16"
    local base = narrow and input:cast("float32") or input
    local values = narrow and source:cast("float32") or source
    local flat = base:contiguous():reshape({ input_state.count })
    local source_flat = values:contiguous():reshape({ source_state.count }):slice(1, 1, count)
    local result = indexed.scatter(flat, 1, coordinates:reshape({ count }), source_flat)
    result = result:reshape(input_state.shape)
    if narrow then result = result:cast("bfloat16") end
    return result
end

function transforms.logit(input, eps)
    tensor_input(input, "logit")
    local state = tensor.state(input)
    assert(state.buffer.dtype == "float32" or state.buffer.dtype == "float64"
        or state.buffer.dtype == "bfloat16", "logit expects a floating-point tensor")
    if eps ~= nil then
        assert(type(eps) == "number" and eps == eps and eps >= 0 and eps <= 0.5,
            "logit eps must be between 0 and 0.5")
    end
    local narrow = state.buffer.dtype == "bfloat16"
    local value = narrow and input:cast("float32") or input
    if eps ~= nil then value = transforms.clamp(value, eps, 1 - eps) end
    local result = op("log", op("div", value, 1 - value))
    return narrow and result:cast("bfloat16") or result
end

local ROUNDING_SAFE_LIMIT = 4503599627370496

local function rounding_prepare(input, name)
    tensor_input(input, name)
    local state = tensor.state(input)
    assert(dtype.is_floating(state.buffer.dtype), name .. " expects a floating-point tensor")
    local narrow = state.buffer.dtype == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local safe = value:abs():lt(ROUNDING_SAFE_LIMIT)
    local clamped = op("where", safe, value, 0)
    return value, safe, clamped, state.buffer.dtype, narrow
end

local function rounding_finish(result, safe, value, original_dtype, narrow)
    local output = op("where", safe, result, value)
    return narrow and output:cast(original_dtype) or output
end

local function truncated_value(value, safe, clamped)
    local whole = clamped:cast("int64"):cast(value:dtype())
    return op("where", safe, whole, value)
end

function transforms.trunc(input)
    local value, safe, clamped, original_dtype, narrow = rounding_prepare(input, "trunc")
    return rounding_finish(truncated_value(value, safe, clamped), safe, value, original_dtype, narrow)
end

function transforms.floor(input)
    local value, safe, clamped, original_dtype, narrow = rounding_prepare(input, "floor")
    local whole = clamped:cast("int64"):cast(value:dtype())
    local adjusted = op("where", whole:gt(value), whole - 1, whole)
    return rounding_finish(adjusted, safe, value, original_dtype, narrow)
end

function transforms.ceil(input)
    local value, safe, clamped, original_dtype, narrow = rounding_prepare(input, "ceil")
    local whole = clamped:cast("int64"):cast(value:dtype())
    local adjusted = op("where", whole:lt(value), whole + 1, whole)
    return rounding_finish(adjusted, safe, value, original_dtype, narrow)
end

function transforms.round(input)
    local value, safe, clamped, original_dtype, narrow = rounding_prepare(input, "round")
    local whole = clamped:cast("int64"):cast(value:dtype())
    local base = op("where", whole:gt(value), whole - 1, whole)
    local fraction = value - base
    local parity = base - 2 * transforms.floor(base / 2)
    local up = transforms.logical_or(fraction:gt(0.5),
        transforms.logical_and(fraction:eq(0.5), parity:ne(0)))
    local result = op("where", up, base + 1, base)
    return rounding_finish(result, safe, value, original_dtype, narrow)
end

function transforms.remainder(input, divisor)
    local state = tensor.state(input)
    tensor_input(input, "remainder")
    assert(dtype.is_floating(state.buffer.dtype), "remainder expects floating-point tensors")
    local divisor_state = tensor.state(divisor)
    if divisor_state == nil then
        assert(type(divisor) == "number" and divisor == divisor, "remainder divisor must be a number or tensor")
    else
        assert(divisor_state.buffer.dtype == state.buffer.dtype and divisor_state.buffer.device == state.buffer.device,
            "remainder inputs must share dtype and device")
        assert(dtype.is_floating(divisor_state.buffer.dtype), "remainder expects floating-point tensors")
    end
    local narrow = state.buffer.dtype == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local other = divisor
    if narrow and divisor_state ~= nil then other = divisor:cast("float32") end
    local quotient = value / other
    local result = value - transforms.floor(quotient) * other
    return narrow and result:cast("bfloat16") or result
end

function transforms.fmod(input, divisor)
    local state = tensor.state(input)
    tensor_input(input, "fmod")
    assert(dtype.is_floating(state.buffer.dtype), "fmod expects floating-point tensors")
    local divisor_state = tensor.state(divisor)
    if divisor_state == nil then
        assert(type(divisor) == "number" and divisor == divisor, "fmod divisor must be a number or tensor")
    else
        assert(divisor_state.buffer.dtype == state.buffer.dtype and divisor_state.buffer.device == state.buffer.device,
            "fmod inputs must share dtype and device")
        assert(dtype.is_floating(divisor_state.buffer.dtype), "fmod expects floating-point tensors")
    end
    local narrow = state.buffer.dtype == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local other = divisor
    if narrow and divisor_state ~= nil then other = divisor:cast("float32") end
    local quotient = value / other
    local result = value - transforms.trunc(quotient) * other
    return narrow and result:cast("bfloat16") or result
end

function transforms.frac(input)
    tensor_input(input, "frac")
    local state = tensor.state(input)
    assert(dtype.is_floating(state.buffer.dtype), "frac expects a floating-point tensor")
    local narrow = state.buffer.dtype == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local result = value - transforms.trunc(value)
    return narrow and result:cast("bfloat16") or result
end

function transforms.deg2rad(input)
    tensor_input(input, "deg2rad")
    local state = tensor.state(input)
    assert(dtype.is_floating(state.buffer.dtype), "deg2rad expects a floating-point tensor")
    local narrow = state.buffer.dtype == "bfloat16"
    local result = (narrow and input:cast("float32") or input) * (math.pi / 180)
    return narrow and result:cast("bfloat16") or result
end

function transforms.rad2deg(input)
    tensor_input(input, "rad2deg")
    local state = tensor.state(input)
    assert(dtype.is_floating(state.buffer.dtype), "rad2deg expects a floating-point tensor")
    local narrow = state.buffer.dtype == "bfloat16"
    local result = (narrow and input:cast("float32") or input) * (180 / math.pi)
    return narrow and result:cast("bfloat16") or result
end

function transforms.xlogy(input, other)
    tensor_input(input, "xlogy")
    local state = tensor.state(input)
    assert(dtype.is_floating(state.buffer.dtype), "xlogy expects floating-point tensors")
    local other_state = tensor.state(other)
    if other_state == nil then
        assert(type(other) == "number" and other == other, "xlogy other must be a number or tensor")
    else
        assert(other_state.buffer.dtype == state.buffer.dtype and other_state.buffer.device == state.buffer.device,
            "xlogy inputs must share dtype and device")
        assert(dtype.is_floating(other_state.buffer.dtype), "xlogy expects floating-point tensors")
    end
    local narrow = state.buffer.dtype == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local divisor = other
    if other_state ~= nil then
        if narrow then divisor = other:cast("float32") end
    else
        divisor = tensor.full_like(value, other)
    end
    local nonzero = value:ne(0)
    local safe_value = op("where", nonzero, value, 1)
    local safe_divisor = op("where", nonzero, divisor, 1)
    local result = op("where", nonzero, safe_value * op("log", safe_divisor), 0)
    return narrow and result:cast("bfloat16") or result
end

function transforms.heaviside(input, values)
    local state = tensor.state(input)
    tensor_input(input, "heaviside")
    assert(dtype.is_floating(state.buffer.dtype), "heaviside expects floating-point tensors")
    local values_state = tensor.state(values)
    if values_state == nil then
        assert(type(values) == "number" and values == values, "heaviside values must be a number or tensor")
    else
        assert(values_state.buffer.dtype == state.buffer.dtype and values_state.buffer.device == state.buffer.device,
            "heaviside inputs must share dtype and device")
        assert(dtype.is_floating(values_state.buffer.dtype), "heaviside expects floating-point tensors")
    end
    local narrow = state.buffer.dtype == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local at_zero = values
    if values_state ~= nil then
        if narrow then at_zero = values:cast("float32") end
    else
        at_zero = tensor.full_like(value, values)
    end
    local positive = value:gt(0)
    local negative = value:lt(0)
    local result = op("where", positive, 1, op("where", negative, 0, at_zero))
    return narrow and result:cast("bfloat16") or result
end

function transforms.copysign(input, other)
    local state = tensor.state(input)
    tensor_input(input, "copysign")
    assert(dtype.is_floating(state.buffer.dtype), "copysign expects floating-point tensors")
    local other_state = tensor.state(other)
    if other_state == nil then
        assert(type(other) == "number" and other == other, "copysign other must be a number or tensor")
    else
        assert(other_state.buffer.dtype == state.buffer.dtype and other_state.buffer.device == state.buffer.device,
            "copysign inputs must share dtype and device")
        assert(dtype.is_floating(other_state.buffer.dtype), "copysign expects floating-point tensors")
    end
    local narrow = state.buffer.dtype == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local sign_source = other
    if other_state ~= nil then
        if narrow then sign_source = other:cast("float32") end
    else
        sign_source = tensor.full_like(value, other)
    end
    local reciprocal = 1 / sign_source
    local negative = transforms.logical_or(sign_source:lt(0),
        transforms.logical_and(sign_source:eq(0), reciprocal:lt(0)))
    local sign = op("where", negative, -1, 1)
    local result = op("abs", value) * sign
    return narrow and result:cast("bfloat16") or result
end

local function divide_operands(input, divisor, name)
    tensor_input(input, name)
    local state = tensor.state(input)
    assert(dtype.is_floating(state.buffer.dtype), name .. " expects floating-point tensors")
    local divisor_state = tensor.state(divisor)
    if divisor_state == nil then
        assert(type(divisor) == "number" and divisor == divisor, name .. " divisor must be a number or tensor")
    else
        assert(divisor_state.buffer.dtype == state.buffer.dtype and divisor_state.buffer.device == state.buffer.device,
            name .. " inputs must share dtype and device")
        assert(dtype.is_floating(divisor_state.buffer.dtype), name .. " expects floating-point tensors")
    end
    local narrow = state.buffer.dtype == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local other = divisor
    if divisor_state ~= nil and narrow then other = divisor:cast("float32") end
    return value, other, narrow
end

function transforms.floor_divide(input, divisor)
    local value, other, narrow = divide_operands(input, divisor, "floor_divide")
    local result = transforms.floor(value / other)
    return narrow and result:cast("bfloat16") or result
end

function transforms.trunc_divide(input, divisor)
    local value, other, narrow = divide_operands(input, divisor, "trunc_divide")
    local result = transforms.trunc(value / other)
    return narrow and result:cast("bfloat16") or result
end

function transforms.nanprod(input, axis, keepdim)
    tensor_input(input, "nanprod")
    local state = tensor.state(input)
    assert(dtype.is_floating(state.buffer.dtype), "nanprod expects a floating-point tensor")
    local narrow = state.buffer.dtype == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local filled = op("where", value:ne(value), 1, value)
    local result = movement.prod(filled, axis, keepdim)
    return narrow and result:cast("bfloat16") or result
end

function transforms.nanargmax(input, axis, keepdim)
    tensor_input(input, "nanargmax")
    local state = tensor.state(input)
    assert(dtype.is_floating(state.buffer.dtype), "nanargmax expects a floating-point tensor")
    local value = state.buffer.dtype == "bfloat16" and input:cast("float32") or input
    local filled = op("where", value:ne(value), -math.huge, value)
    return filled:argmax(axis, keepdim)
end

function transforms.nanargmin(input, axis, keepdim)
    tensor_input(input, "nanargmin")
    local state = tensor.state(input)
    assert(dtype.is_floating(state.buffer.dtype), "nanargmin expects a floating-point tensor")
    local value = state.buffer.dtype == "bfloat16" and input:cast("float32") or input
    local filled = op("where", value:ne(value), math.huge, value)
    return filled:argmin(axis, keepdim)
end

function transforms.isin(elements, test_elements, options)
    tensor_input(elements, "isin")
    local element_state = tensor.state(elements)
    local test_state = assert(tensor.state(test_elements), "isin expects tensors")
    assert(element_state.buffer.device == test_state.buffer.device, "isin tensors must share a device")
    assert(options == nil or type(options) == "table", "isin options must be a table")
    options = options or {}
    for key in pairs(options) do
        assert(key == "invert" or key == "assume_unique", "unknown isin option: " .. tostring(key))
    end
    assert(options.invert == nil or type(options.invert) == "boolean", "isin invert must be a boolean")
    assert(options.assume_unique == nil or type(options.assume_unique) == "boolean",
        "isin assume_unique must be a boolean")
    local invert = options.invert == true
    local shape = element_state.shape
    local n, m = element_state.count, test_state.count
    if n == 0 or m == 0 then
        return tensor.full(shape, invert, { device = element_state.buffer.device, dtype = "bool" })
    end
    local left, right = elements, test_elements
    local narrow = element_state.buffer.dtype == "bfloat16" or test_state.buffer.dtype == "bfloat16"
    if narrow then
        left = left:cast("float32")
        right = right:cast("float32")
    end
    left = left:contiguous():reshape({ n, 1 })
    right = right:contiguous():reshape({ 1, m })
    local matches = comparisons.eq(left, right):any(2, false):reshape(shape)
    return invert and transforms.logical_not(matches) or matches
end

function transforms.count_nonzero(input, options)
    tensor_input(input, "count_nonzero")
    if options == nil then options = {} end
    assert(type(options) == "table", "count_nonzero options must be a table")
    for key in pairs(options) do
        assert(key == "axis" or key == "keepdim", "unknown count_nonzero option: " .. tostring(key))
    end
    assert(options.keepdim == nil or type(options.keepdim) == "boolean",
        "count_nonzero keepdim must be a boolean")
    local selected = op("where", input:ne(0), 1, 0)
    local result
    if options.axis == nil then
        result = selected:sum()
    else
        local rank = #tensor.state(input).shape
        local axis = options.axis
        assert(type(axis) == "number" and axis % 1 == 0 and math.abs(axis) < 2^53,
            "count_nonzero axis must be an exact integer")
        if axis < 0 then axis = rank + axis + 1 end
        assert(axis >= 1 and axis <= rank, "count_nonzero axis is out of range")
        result = selected:sum(axis, options.keepdim == true)
    end
    return result:cast("int64")
end

local function finite_value(value, label)
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
        label .. " must be a finite number")
    return value
end

function transforms.addcmul(input, tensor1, tensor2, value)
    tensor_input(input, "addcmul")
    tensor_input(tensor1, "addcmul")
    tensor_input(tensor2, "addcmul")
    if value == nil then value = 1 end
    value = finite_value(value, "addcmul value")
    return input + (tensor1 * tensor2) * value
end

function transforms.addcdiv(input, tensor1, tensor2, value)
    tensor_input(input, "addcdiv")
    tensor_input(tensor1, "addcdiv")
    tensor_input(tensor2, "addcdiv")
    if value == nil then value = 1 end
    value = finite_value(value, "addcdiv value")
    return input + (tensor1 / tensor2) * value
end

function transforms.lerp(start, finish, weight)
    tensor_input(start, "lerp")
    tensor_input(finish, "lerp")
    assert(type(weight) == "number" or tensor.state(weight),
        "lerp weight must be a number or tensor")
    if type(weight) == "number" then finite_value(weight, "lerp weight") end
    return start + weight * (finish - start)
end

function transforms.hypot(left, right)
    tensor_input(left, "hypot")
    tensor_input(right, "hypot")
    local narrow = tensor.state(left).buffer.dtype == "bfloat16"
        or tensor.state(right).buffer.dtype == "bfloat16"
    if narrow then
        if tensor.state(left).buffer.dtype == "bfloat16" then left = left:cast("float32") end
        if tensor.state(right).buffer.dtype == "bfloat16" then right = right:cast("float32") end
        if tensor.state(left).buffer.dtype ~= "float32" then left = left:cast("float32") end
        if tensor.state(right).buffer.dtype ~= "float32" then right = right:cast("float32") end
    end
    local result = (left * left + right * right):sqrt()
    return narrow and result:cast("bfloat16") or result
end

function transforms.logaddexp2(left, right)
    tensor_input(left, "logaddexp2")
    tensor_input(right, "logaddexp2")
    local maximum = op("maximum", left, right)
    local difference = (left - right):abs()
    local tail = op("log1p", op("exp", difference * (-math.log(2))))
    return maximum + tail / math.log(2)
end

function transforms.diff(input, options)
    tensor_input(input, "diff")
    if options == nil then options = {} end
    assert(type(options) == "table", "diff options must be a table")
    for key in pairs(options) do
        assert(key == "axis" or key == "n", "unknown diff option: " .. tostring(key))
    end
    local state = tensor.state(input)
    local rank = #state.shape
    assert(rank >= 1, "diff expects a tensor with at least one axis")
    local axis = options.axis == nil and rank or options.axis
    assert(type(axis) == "number" and axis % 1 == 0 and math.abs(axis) < 2^53,
        "diff axis must be an exact integer")
    if axis < 0 then axis = rank + axis + 1 end
    assert(axis >= 1 and axis <= rank, "diff axis is out of range")
    local order = options.n == nil and 1 or options.n
    assert(type(order) == "number" and order >= 1 and order < 2^53 and order % 1 == 0,
        "diff n must be a positive exact integer")
    local narrow = state.buffer.dtype == "bfloat16"
    local current = narrow and input:cast("float32") or input
    for _ = 1, order do
        local extent = current:shape()[axis]
        if extent <= 1 then return narrow and current:slice(axis, 1, 0):cast("bfloat16") or current:slice(axis, 1, 0) end
        local right = current:slice(axis, 2, extent)
        local left = current:slice(axis, 1, extent - 1)
        current = op("sub", right, left)
    end
    return narrow and current:cast("bfloat16") or current
end

function transforms.sign(input)
    tensor_input(input, "sign")
    local narrow = tensor.state(input).buffer.dtype == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local nan = value:ne(value)
    local result = op("where", value:gt(0), 1, op("where", value:lt(0), -1, 0))
    result = op("where", nan, value, result)
    return narrow and result:cast("bfloat16") or result
end

local function truthy(value, name)
    tensor_input(value, name)
    local state = tensor.state(value)
    local current = state.buffer.dtype == "bool" and value:cast("float32") or value
    return current:ne(0)
end

function transforms.logical_not(input)
    return op("where", truthy(input, "logical_not"), 0, 1):cast("bool")
end

function transforms.logical_and(left, right)
    local a, b = truthy(left, "logical_and"), truthy(right, "logical_and")
    return (a * b):cast("bool")
end

function transforms.logical_or(left, right)
    local a, b = truthy(left, "logical_or"), truthy(right, "logical_or")
    return (a + b):gt(0):cast("bool")
end

function transforms.logical_xor(left, right)
    local a, b = truthy(left, "logical_xor"), truthy(right, "logical_xor")
    return (a + b):eq(1):cast("bool")
end

function transforms.isclose(input, other, options)
    tensor_input(input, "isclose")
    tensor_input(other, "isclose")
    if options == nil then options = {} end
    assert(type(options) == "table", "isclose options must be a table")
    for key in pairs(options) do
        assert(key == "rtol" or key == "atol" or key == "equal_nan",
            "unknown isclose option: " .. tostring(key))
    end
    local rtol = options.rtol == nil and 1e-5 or options.rtol
    local atol = options.atol == nil and 1e-8 or options.atol
    assert(type(rtol) == "number" and rtol >= 0 and rtol < math.huge,
        "isclose rtol must be finite and non-negative")
    assert(type(atol) == "number" and atol >= 0 and atol < math.huge,
        "isclose atol must be finite and non-negative")
    assert(options.equal_nan == nil or type(options.equal_nan) == "boolean",
        "isclose equal_nan must be a boolean")
    local first, second = tensor.state(input), tensor.state(other)
    assert(first.buffer.device == second.buffer.device, "isclose inputs must share a device")
    for _, current in ipairs({ first, second }) do
        local format = current.buffer.dtype
        assert(format == "float32" or format == "float64" or format == "bfloat16",
            "isclose supports float32, float64, and bfloat16 tensors")
    end
    assert((first.buffer.dtype == "float64") == (second.buffer.dtype == "float64"),
        "isclose inputs must share float64 usage")
    local left = first.buffer.dtype == "bfloat16" and input:cast("float32") or input
    local right = second.buffer.dtype == "bfloat16" and other:cast("float32") or other
    local tolerance = atol + rtol * right:abs()
    local close = (left - right):abs():le(tolerance)
    if options.equal_nan then
        local both_nan = op("where", left:ne(left), right:ne(right), 0)
        close = op("where", both_nan:gt(0), 1, close)
    end
    return close:cast("bool")
end

function transforms.logcumsumexp(input, axis)
    tensor_input(input, "logcumsumexp")
    local state = tensor.state(input)
    local rank = #state.shape
    assert(rank >= 1, "logcumsumexp expects at least one axis")
    if axis == nil then axis = rank end
    assert(type(axis) == "number" and axis % 1 == 0 and math.abs(axis) < 2^53,
        "logcumsumexp axis must be an exact integer")
    if axis < 0 then axis = rank + axis + 1 end
    assert(axis >= 1 and axis <= rank, "logcumsumexp axis is out of range")
    local extent = state.shape[axis]
    if extent == 0 then return input:clone() end
    local narrow = state.buffer.dtype == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local pieces, running = {}, nil
    for index = 1, extent do
        local part = value:slice(axis, index, index)
        running = running == nil and part or op("logaddexp", running, part)
        pieces[index] = running
    end
    local result = joining.concat(pieces, axis)
    return narrow and result:cast("bfloat16") or result
end

function transforms.nan_to_num(input, options)
    tensor_input(input, "nan_to_num")
    if options == nil then options = {} end
    assert(type(options) == "table", "nan_to_num options must be a table")
    for key in pairs(options) do
        assert(key == "nan" or key == "posinf" or key == "neginf",
            "unknown nan_to_num option: " .. tostring(key))
    end
    local state = tensor.state(input)
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "nan_to_num supports float32, float64, and bfloat16 tensors")
    local max_finite = format == "float64" and 1.7976931348623157e308
        or (format == "bfloat16" and 3.3895313892515355e38 or 3.4028234663852886e38)
    local nan_value = options.nan == nil and 0 or options.nan
    local positive = options.posinf == nil and max_finite or options.posinf
    local negative = options.neginf == nil and -max_finite or options.neginf
    for _, value in ipairs({ nan_value, positive, negative }) do
        assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
            "nan_to_num replacement values must be finite numbers")
    end
    local narrow = format == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local result = op("where", value:ne(value), nan_value, value)
    result = op("where", result:eq(math.huge), positive, result)
    result = op("where", result:eq(-math.huge), negative, result)
    return narrow and result:cast("bfloat16") or result
end

function transforms.isposinf(input)
    tensor_input(input, "isposinf")
    local state = tensor.state(input)
    assert(state.buffer.dtype == "float32" or state.buffer.dtype == "float64"
        or state.buffer.dtype == "bfloat16", "isposinf supports float32, float64, and bfloat16 tensors")
    local value = state.buffer.dtype == "bfloat16" and input:cast("float32") or input
    return value:eq(math.huge):cast("bool")
end

function transforms.isneginf(input)
    tensor_input(input, "isneginf")
    local state = tensor.state(input)
    assert(state.buffer.dtype == "float32" or state.buffer.dtype == "float64"
        or state.buffer.dtype == "bfloat16", "isneginf supports float32, float64, and bfloat16 tensors")
    local value = state.buffer.dtype == "bfloat16" and input:cast("float32") or input
    return value:eq(-math.huge):cast("bool")
end

local function nan_reduction(input, axis, keepdim, average, name)
    tensor_input(input, name)
    local state = tensor.state(input)
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        name .. " supports float32, float64, and bfloat16 tensors")
    local narrow = format == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local nan_mask = value:ne(value)
    local clean = op("where", nan_mask, 0, value)
    local total = clean:sum(axis, keepdim)
    if not average then return narrow and total:cast("bfloat16") or total end
    local count = op("where", nan_mask, 0, 1):sum(axis, keepdim)
    local empty = count:eq(0)
    local safe = op("where", empty, 1, count)
    local result = op("where", empty, 0 / 0, total / safe)
    return narrow and result:cast("bfloat16") or result
end

function transforms.nansum(input, axis, keepdim)
    return nan_reduction(input, axis, keepdim, false, "nansum")
end

function transforms.nanmean(input, axis, keepdim)
    return nan_reduction(input, axis, keepdim, true, "nanmean")
end

local function nan_prepare(input, axis, keepdim, name)
    tensor_input(input, name)
    local state = tensor.state(input)
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        name .. " supports float32, float64, and bfloat16 tensors")
    local narrow = format == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local mask = value:ne(value)
    local clean = op("where", mask, 0, value)
    return value, mask, clean, narrow
end

local function nan_extreme(input, axis, keepdim, maximum, name)
    local value, mask, _, narrow = nan_prepare(input, axis, keepdim, name)
    local fill = maximum and -math.huge or math.huge
    local filled = op("where", mask, fill, value)
    local result = maximum and filled:max(axis, keepdim) or filled:min(axis, keepdim)
    local count = op("where", mask, 0, 1):sum(axis, keepdim)
    local empty = count:eq(0)
    result = op("where", empty, 0 / 0, result)
    return narrow and result:cast("bfloat16") or result
end

function transforms.nanmax(input, axis, keepdim)
    return nan_extreme(input, axis, keepdim, true, "nanmax")
end

function transforms.nanmin(input, axis, keepdim)
    return nan_extreme(input, axis, keepdim, false, "nanmin")
end

function transforms.nanvar(input, axis, keepdim, correction)
    if correction == nil then correction = 0 end
    assert(type(correction) == "number" and correction == correction and math.abs(correction) < math.huge,
        "nanvar correction must be finite")
    local value, mask, clean, narrow = nan_prepare(input, axis, keepdim, "nanvar")
    local count = op("where", mask, 0, 1):sum(axis, true)
    local empty = count:eq(0)
    local total = clean:sum(axis, true)
    local safe_count = op("where", empty, 1, count)
    local mean = op("where", empty, 0, total / safe_count)
    local centered = op("where", mask, 0, value - mean)
    local sumsq = (centered * centered):sum(axis, true)
    local denominator = count - correction
    local invalid = denominator:le(0)
    local safe_denominator = op("where", invalid, 1, denominator)
    local result = op("where", invalid, 0 / 0, sumsq / safe_denominator)
    if keepdim ~= true then
        result = axis == nil and result:squeeze() or result:squeeze(axis)
    end
    return narrow and result:cast("bfloat16") or result
end

function transforms.nanstd(input, axis, keepdim, correction)
    local variance = transforms.nanvar(input, axis, keepdim, correction)
    return variance:sqrt()
end

function transforms.square(input)
    tensor_input(input, "square")
    local narrow = tensor.state(input).buffer.dtype == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local result = op("mul", value, value)
    return narrow and result:cast("bfloat16") or result
end

function transforms.rsqrt(input)
    tensor_input(input, "rsqrt")
    local narrow = tensor.state(input).buffer.dtype == "bfloat16"
    local value = narrow and input:cast("float32") or input
    local result = op("div", 1, op("sqrt", value))
    return narrow and result:cast("bfloat16") or result
end

function transforms.where(mask, yes, no)
local condition = tensor.state(mask)
if condition ~= nil then
    local format = condition.buffer.dtype
    if format == "int32" or format == "int64" or format == "bfloat16" then
        mask = mask:cast("float32"):ne(0)
        local target = tensor.state(yes) or tensor.state(no)
        if target ~= nil then
            local target_dtype = target.buffer.dtype
            if mask:dtype() ~= target_dtype then
                assert(target_dtype == "float32" or target_dtype == "float64" or target_dtype == "bfloat16",
                    "where alternatives must be float32, float64, or bfloat16 tensors")
                mask = mask:cast(target_dtype)
            end
        end
    elseif format ~= "bool" and format ~= "float32" and format ~= "float64" then
        error("where mask must be a boolean or numeric tensor", 2)
    elseif format == "float32" or format == "float64" then
        local target = tensor.state(yes) or tensor.state(no)
        if target ~= nil then
            local target_dtype = target.buffer.dtype
            assert(target_dtype == "float32" or target_dtype == "float64" or target_dtype == "bfloat16",
                "where alternatives must be float32, float64, or bfloat16 tensors")
            if target_dtype ~= format then
                if format == "float64" then mask = mask:ne(0) end
                mask = mask:cast(target_dtype)
            end
        end
    end
end
return op("where", mask, yes, no)
end

return transforms
