-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cumsum = require("snowmoon.ops.primitives.reductions")
local dtype = require("snowmoon.core.dtype")
local joining = require("snowmoon.ops.primitives.concat")
local layout = require("snowmoon.core.layout")
local order = require("snowmoon.ops.primitives.order")
local tensor = require("snowmoon.core.tensor")

local stats = {}

local function tensor_state(value, name)
    return assert(tensor.state(value), name .. " expects a tensor")
end

local function normalize_axis(axis, rank, name)
    assert(type(axis) == "number" and axis % 1 == 0 and math.abs(axis) < 2^53,
        name .. " axis must be an exact integer")
    if axis < 0 then axis = rank + axis + 1 end
    assert(axis >= 1 and axis <= rank, name .. " axis is out of range")
    return axis
end

local function selection_result(input, axis, position, keepdim, name)
    if axis == nil then
        local state = tensor_state(input, name)
        local rank = #state.shape
        if rank == 0 then
            local index = tensor.full({}, 1, { device = state.buffer.device, dtype = "int64" })
            return input:clone(), index
        end
        assert(state.count > 0, name .. " requires a non-empty tensor")
        local flat = input:contiguous():reshape({ state.count })
        position = assert(position or math.floor((state.count + 1) / 2))
        assert(type(position) == "number" and position >= 1 and position <= state.count and position % 1 == 0,
            name .. " position is out of range")
        local sorted, indices = order.sort(flat, 1, { dtype = "int64" })
        local value = sorted:select(1, position)
        local index = indices:select(1, position)
        if keepdim then
            local shape = {}
            for dimension = 1, rank do shape[dimension] = 1 end
            return value:reshape(shape), index:reshape(shape)
        end
        return value, index
    end
    local state = tensor_state(input, name)
    local rank = #state.shape
    axis = normalize_axis(axis, rank, name)
    local extent = state.shape[axis]
    assert(extent > 0, name .. " requires a non-empty tensor")
    position = assert(position or math.floor((extent + 1) / 2))
    assert(type(position) == "number" and position >= 1 and position <= extent and position % 1 == 0,
        name .. " position is out of range")
    local sorted, indices = order.sort(input, axis, { dtype = "int64" })
    if keepdim then
        return sorted:slice(axis, position, position), indices:slice(axis, position, position)
    end
    return sorted:select(axis, position), indices:select(axis, position)
end

function stats.median(input, axis, keepdim)
    tensor_state(input, "median")
    assert(keepdim == nil or type(keepdim) == "boolean", "median keepdim must be a boolean")
    if axis == nil then
        return (selection_result(input, nil, nil, keepdim == true, "median"))
    end
    return selection_result(input, axis, nil, keepdim == true, "median")
end

function stats.kthvalue(input, k, axis, keepdim)
    tensor_state(input, "kthvalue")
    assert(type(k) == "number" and k >= 1 and k < 2^53 and k % 1 == 0,
        "kthvalue k must be a positive exact integer")
    assert(keepdim == nil or type(keepdim) == "boolean", "kthvalue keepdim must be a boolean")
    return selection_result(input, axis, k, keepdim == true, "kthvalue")
end

local function integration_options(options, rank, name, allow_initial)
    if options == nil then options = {} end
    assert(type(options) == "table", name .. " options must be a table")
    for key in pairs(options) do
        assert(key == "dx" or key == "dim" or key == "x" or (allow_initial and key == "initial"),
            "unknown " .. name .. " option: " .. tostring(key))
    end
    local axis = options.dim == nil and rank or normalize_axis(options.dim, rank, name)
    assert(options.dx == nil or options.x == nil, name .. " dx and x cannot be combined")
    local dx = options.dx == nil and 1 or options.dx
    assert(type(dx) == "number" and dx == dx and math.abs(dx) < math.huge, name .. " dx must be finite")
    local x = options.x
    if x ~= nil then tensor_state(x, name) end
    local initial = options.initial
    if initial ~= nil then
        assert(type(initial) == "number" and initial == initial and math.abs(initial) < math.huge,
            name .. " initial must be finite")
    end
    return axis, dx, x, initial
end

local function shape_with_extent(shape, axis, extent)
    local result = layout.copy(shape)
    result[axis] = extent
    return result
end

local function integration(input, options, name, cumulative)
    local state = tensor_state(input, name)
    local rank = #state.shape
    assert(rank >= 1, name .. " expects a tensor with at least one dimension")
    assert(dtype.is_floating(state.buffer.dtype), name .. " expects a floating-point tensor")
    local axis, dx, x, initial = integration_options(options, rank, name, cumulative)
    local extent = state.shape[axis]
    if x ~= nil then
        local x_state = tensor_state(x, name)
        assert(#x_state.shape == 1 and x_state.shape[1] == extent, name .. " x must match the integrated axis length")
        assert(x_state.buffer.device == state.buffer.device and x_state.buffer.dtype == state.buffer.dtype,
            name .. " x must share dtype and device")
        assert(dtype.is_floating(x_state.buffer.dtype), name .. " expects floating-point tensors")
    end
    local narrow = state.buffer.dtype == "bfloat16"
    if extent < 2 then
        if cumulative then
            if initial ~= nil then
                return tensor.full(shape_with_extent(state.shape, axis, 1), initial,
                    { device = state.buffer.device, dtype = state.buffer.dtype })
            end
            return input:slice(axis, 1, 0):clone()
        end
        local shape = layout.copy(state.shape)
        table.remove(shape, axis)
        return tensor.full(shape, 0, { device = state.buffer.device, dtype = state.buffer.dtype })
    end
    local value = narrow and input:cast("float32") or input
    local coordinate = x
    if coordinate ~= nil and narrow then coordinate = coordinate:cast("float32") end
    local left = value:slice(axis, 1, extent - 1)
    local right = value:slice(axis, 2, extent)
    local average = (left + right) * 0.5
    local contributions
    if coordinate ~= nil then
        local spacing = coordinate:slice(1, 2, extent) - coordinate:slice(1, 1, extent - 1)
        local view_shape = {}
        for dimension = 1, rank do view_shape[dimension] = dimension == axis and extent - 1 or 1 end
        contributions = average * spacing:reshape(view_shape)
    else
        contributions = average * dx
    end
    local result
    if cumulative then
        result = cumsum(contributions, axis)
        if narrow then result = result:cast("bfloat16") end
        if initial ~= nil then
            local prefix = tensor.full(shape_with_extent(state.shape, axis, 1), initial,
                { device = state.buffer.device, dtype = result:dtype() })
            result = joining.concat({ prefix, result }, axis)
        end
    else
        result = contributions:sum(axis, false)
        if narrow then result = result:cast("bfloat16") end
    end
    return result
end

function stats.trapezoid(input, options)
    return integration(input, options, "trapezoid", false)
end

function stats.cumulative_trapezoid(input, options)
    return integration(input, options, "cumulative_trapezoid", true)
end

local QUANTILE_METHODS = { linear = true, lower = true, higher = true, midpoint = true }

local function quantile_q_values(q)
    if type(q) == "number" then
        assert(q == q and q >= 0 and q <= 1, "quantile q must be a finite number between 0 and 1")
        return { q }, true
    end
    if type(q) == "table" then
        local state = tensor.state(q)
        if state then
            assert(#state.shape == 1, "quantile q tensor must be one-dimensional")
            assert(state.shape[1] > 0, "quantile q must be non-empty")
            local values = {}
            for index = 1, state.shape[1] do
                local value = tonumber(q:get(index))
                assert(value == value and value >= 0 and value <= 1,
                    "quantile q values must be finite numbers between 0 and 1")
                values[index] = value
            end
            return values, false
        end
        assert(#q > 0, "quantile q must be non-empty")
        local values = {}
        for index = 1, #q do
            local value = q[index]
            assert(type(value) == "number" and value == value and value >= 0 and value <= 1,
                "quantile q values must be finite numbers between 0 and 1")
            values[index] = value
        end
        return values, false
    end
    error("quantile q must be a number, dense array, or one-dimensional tensor", 0)
end

local function quantile_options(options, rank)
    if options == nil then options = {} end
    assert(type(options) == "table", "quantile options must be a table")
    for key in pairs(options) do
        assert(key == "axis" or key == "dim" or key == "keepdim" or key == "method",
            "unknown quantile option: " .. tostring(key))
    end
    assert(not (options.axis ~= nil and options.dim ~= nil), "quantile axis and dim cannot be combined")
    local axis = options.axis ~= nil and options.axis or options.dim
    if axis ~= nil then axis = normalize_axis(axis, rank, "quantile") end
    assert(options.keepdim == nil or type(options.keepdim) == "boolean", "quantile keepdim must be a boolean")
    local method = options.method == nil and "linear" or options.method
    assert(QUANTILE_METHODS[method] == true,
        "quantile method must be linear, lower, higher, or midpoint")
    return axis, options.keepdim == true, method
end

local function quantile_from_sorted(sorted, axis, extent, q, method)
    local position = (extent - 1) * q + 1
    local lower = math.floor(position)
    local higher = math.ceil(position)
    local low = sorted:select(axis, lower)
    local high = sorted:select(axis, higher)
    if method == "lower" or lower == higher then return low end
    if method == "higher" then return high end
    if method == "midpoint" then return (low + high) * 0.5 end
    local fraction = position - lower
    return low * (1 - fraction) + high * fraction
end

function stats.quantile(input, q, options)
    local state = tensor_state(input, "quantile")
    local rank = #state.shape
    local axis, keepdim, method = quantile_options(options, rank)
    assert(dtype.is_floating(state.buffer.dtype), "quantile expects a floating-point tensor")
    local q_values, scalar_q = quantile_q_values(q)
    local narrow = state.buffer.dtype == "bfloat16"
    local source = narrow and input:cast("float32") or input
    local results = {}
    if axis == nil then
        assert(state.count > 0, "quantile requires a non-empty tensor")
        local sorted, _ = order.sort(source:contiguous():reshape({ state.count }), 1, { dtype = "int64" })
        for index, value in ipairs(q_values) do
            local result = quantile_from_sorted(sorted, 1, state.count, value, method)
            if keepdim then
                if rank == 0 then
                    result = result:reshape({})
                else
                    local shape = {}
                    for dimension = 1, rank do shape[dimension] = 1 end
                    result = result:reshape(shape)
                end
            end
            if narrow then result = result:cast("bfloat16") end
            results[index] = result
        end
    else
        local extent = state.shape[axis]
        assert(extent > 0, "quantile requires a non-empty tensor")
        local sorted, _ = order.sort(source, axis, { dtype = "int64" })
        for index, value in ipairs(q_values) do
            local result = quantile_from_sorted(sorted, axis, extent, value, method)
            if keepdim then result = result:unsqueeze(axis) end
            if narrow then result = result:cast("bfloat16") end
            results[index] = result
        end
    end
    if scalar_q then return results[1] end
    if #results == 1 then
        return results[1]:unsqueeze(1)
    end
    return joining.stack(results, 1)
end


return stats
