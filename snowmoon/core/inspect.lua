-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local tensor = require("snowmoon.core.tensor")

local function tensor_state(value, label)
    return assert(tensor.state(value), label .. " expects a tensor")
end
local function shape_query(input)
    local current = tensor_state(input, "shape")
    local result = {}
    for axis, extent in ipairs(current.shape) do result[axis] = extent end
    return result
end
local function numel_query(input) return tensor_state(input, "numel").count end
local function device_query(input) return tensor_state(input, "device").buffer.device end
local function dtype_query(input) return tensor_state(input, "dtype").buffer.dtype end
local function item_query(input)
    tensor_state(input, "item")
    return input:item()
end
local function dim_query(input) return #tensor_state(input, "dim").shape end
local function contiguous_query(input)
    tensor_state(input, "contiguous")
    return input:contiguous()
end
local function requires_grad_query(input)
    tensor_state(input, "requires_grad")
    return input:requires_grad() and true or false
end
local function requires_grad_set(input, flag)
    tensor_state(input, "requires_grad_")
    assert(flag == nil or type(flag) == "boolean", "requires_grad_ flag must be a boolean")
    return input:requires_grad_(flag)
end
local function strides_query(input)
    local current = tensor_state(input, "strides")
    local result = {}
    for axis, extent in ipairs(current.strides) do result[axis] = extent end
    return result
end
local function offset_query(input) return tensor_state(input, "offset").offset end
local function is_contiguous_query(input) return layout.is_contiguous(tensor_state(input, "is_contiguous")) end
local function is_floating_query(input) return dtype.is_floating(tensor_state(input, "is_floating").buffer.dtype) end
local function is_integer_query(input) return dtype.is_integer(tensor_state(input, "is_integer").buffer.dtype) end
local function is_bool_query(input) return tensor_state(input, "is_bool").buffer.dtype == "bool" end
local function is_cpu_query(input) return tensor_state(input, "is_cpu").buffer.device == "cpu" end
local function is_cuda_query(input) return tensor_state(input, "is_cuda").buffer.device == "cuda" end
local function size_query(input)
    local current = tensor_state(input, "size")
    local result = {}
    for axis, extent in ipairs(current.shape) do result[axis] = extent end
    return result
end
local function stride_query(input, axis)
    local current = tensor_state(input, "stride")
    if axis == nil then
        local result = {}
        for index in ipairs(current.strides) do result[index] = current.strides[index] end
        return result
    end
    assert(type(axis) == "number" and axis % 1 == 0 and math.abs(axis) < 2^53,
        "stride axis must be an exact integer")
    if axis < 0 then axis = #current.shape + axis + 1 end
    assert(axis >= 1 and axis <= #current.shape, "stride axis is out of range")
    return current.strides[axis]
end
local function finfo(name)
    assert(type(name) == "string", "finfo expects a dtype name")
    local info = {
        float32 = { bits = 32, eps = 1.1920928955078125e-7, max = 3.4028234663852886e38,
            min = -3.4028234663852886e38, tiny = 1.1754943508222875e-38 },
        float64 = { bits = 64, eps = 2.220446049250313e-16, max = 1.7976931348623157e308,
            min = -1.7976931348623157e308, tiny = 2.2250738585072014e-308 },
        float16 = { bits = 16, eps = 0.0009765625, max = 65504, min = -65504, tiny = 6.103515625e-5 },
        bfloat16 = { bits = 16, eps = 0.0078125, max = 3.3895313892515355e38,
            min = -3.3895313892515355e38, tiny = 1.1754943508222875e-38 },
    }
    local selected = assert(info[name], "finfo expects a floating-point dtype")
    local result = {}
    for key, value in pairs(selected) do result[key] = value end
    result.dtype = name
    return result
end

local function iinfo(name)
    assert(type(name) == "string", "iinfo expects a dtype name")
    local info = {
        int32 = { bits = 32, min = -2147483648, max = 2147483647 },
        int64 = { bits = 64, min = -9223372036854775808LL, max = 9223372036854775807LL },
    }
    local selected = assert(info[name], "iinfo expects int32 or int64")
    local result = {}
    for key, value in pairs(selected) do result[key] = value end
    result.dtype = name
    return result
end

local function element_size(input)
    local state = tensor_state(input, "element_size")
    return dtype.resolve(state.buffer.dtype).bytes
end
local function storage_offset(input)
    return tensor_state(input, "storage_offset").offset
end
local function nbytes(input)
    local state = tensor_state(input, "nbytes")
    return state.count * dtype.resolve(state.buffer.dtype).bytes
end

local function is_same_size(input, other)
    local first = tensor_state(input, "is_same_size")
    local second = tensor_state(other, "is_same_size")
    return layout.same_shape(first.shape, second.shape)
end

return {
    finfo = finfo, iinfo = iinfo,
    element_size = element_size, itemsize = element_size,
    storage_offset = storage_offset, nbytes = nbytes, is_same_size = is_same_size,
    shape = shape_query, size = size_query, stride = stride_query,
    numel = numel_query, device = device_query, dtype = dtype_query,
    item = item_query, dim = dim_query, contiguous = contiguous_query,
    requires_grad = requires_grad_query, requires_grad_ = requires_grad_set,
    strides = strides_query, offset = offset_query, is_contiguous = is_contiguous_query,
    is_floating_point = is_floating_query, is_integer = is_integer_query,
    is_bool = is_bool_query, is_cpu = is_cpu_query, is_cuda = is_cuda_query,
}
