-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local cuda_apply = require("snowmoon.backend.cuda.rope_apply")
local device = require("snowmoon.core.device")
local dtype = require("snowmoon.core.dtype")
local tensor = require("snowmoon.core.tensor")
local make_tables = require("snowmoon.ops.composites.rope_tables")
local joining = require("snowmoon.ops.primitives.concat")
local layout_module = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local rope_scaling = require("snowmoon.ops.composites.rope_scaling")
local replay = require("snowmoon.core.replay")
local op = registry.call

local rope = {}
local apply_options = { dims = true, layout = true, base = true, position_offset = true, positions = true,
    tables = true, scaling_factor = true, scaling = true }
local table_options = { dims = true, base = true, position_offset = true, device = true,
    scaling_factor = true, scaling = true, dtype = true }

local function options_for(options, allowed, label)
    assert(options == nil or type(options) == "table", label .. " expects an options table")
    options = options or {}
    for key in pairs(options) do
        assert(allowed[key], "unknown " .. label .. " option: " .. tostring(key))
    end
    return options
end

local function rotary_width(value)
    assert(type(value) == "number" and value > 0 and value < 2^53 and value % 2 == 0,
        "rope dims must be a positive even integer")
    return value
end

local function base(value)
    if value == nil then return 10000 end
    assert(type(value) == "number" and value >= 1 and dtype.scalar(value) < math.huge,
        "rope base must be finite in float32 and at least 1")
    return dtype.scalar(value)
end

local function scaling_factor(value)
    if value == nil then return 1 end
    local scaled = dtype.scalar(value)
    assert(type(value) == "number" and value > 0 and scaled > 0 and scaled < math.huge,
        "rope scaling_factor must be positive and finite in float32")
    return scaled
end

local function offset(value, time)
    if value == nil then return 0 end
    assert(type(value) == "number" and math.abs(value) < 2^53 and value % 1 == 0
        and value + math.max(0, time - 1) < 2^53, "rope position range must fit exact Lua integers")
    return value
end

local function scaling_plan(config)
    assert(config.scaling == nil or config.scaling_factor == nil,
        "rope scaling and scaling_factor are mutually exclusive")
    if config.scaling ~= nil then
        local normalized = rope_scaling.normalize(config.scaling, "rope scaling")
        if normalized == nil then return 1, nil end
        if normalized.type == "linear" then return scaling_factor(normalized.factor), nil end
        return 1, normalized
    end
    return scaling_factor(config.scaling_factor), nil
end

local function position_shape(positions)
    local state = tensor.state(positions)
    assert(state and dtype.is_integer(state.buffer.dtype) and (#state.shape == 1 or #state.shape == 2),
        "rope positions must be an int32 or int64 tensor with shape [time] or [batch, time]")
    return state, state.shape[#state.shape]
end

local function rotate_adjoint(gradient, tables, plan)
    local state = tensor.state(gradient)
    local table_shape = tensor.state(tables).shape
    local batch, heads, time = state.shape[1], state.shape[2], state.shape[3]
    local width = plan.width
    local coefficients
    if #table_shape == 2 then
        coefficients = tables:reshape({ 1, 1, table_shape[1], table_shape[2] })
    else
        coefficients = tables:reshape({ table_shape[1], 1, table_shape[2], table_shape[3] })
    end
    local half = width / 2
    local cosine = coefficients:slice(4, 1, half)
    local sine = coefficients:slice(4, half + 1, width)
    local interleaved = plan.mode == 1
    local a = interleaved and gradient:slice(4, 1, width, 2) or gradient:slice(4, 1, half)
    local b = interleaved and gradient:slice(4, 2, width, 2) or gradient:slice(4, half + 1, width)
    local left = a * cosine + b * sine
    local right = b * cosine - a * sine
    local output
    if interleaved then
        output = joining.stack({ left, right }, 5):reshape({ batch, heads, time, width })
    else
        output = joining.concat({ left, right }, 4)
    end
    return output
end

registry.define{
    name = "rope_apply_cuda", arity = 2, parameters = 2, internal = true, mixed_dtypes = true, bfloat16 = true,
    shape = function(inputs, width, mode)
        local input, tables = inputs[1], inputs[2]
        local shape = input.shape
        local table_shape = tables.shape
        assert((#table_shape == 2 and table_shape[1] == shape[3] and table_shape[2] == width)
            or (#table_shape == 3 and table_shape[1] == shape[1] and table_shape[2] == shape[3]
                and table_shape[3] == width),
            "rope tables must match the batch, time and rotary dimensions")
        return { shape = shape, width = width, half = width / 2, mode = mode,
            batch = shape[1], heads = shape[2], time = shape[3],
            explicit = #table_shape == 3 }
    end,
    forward = { cuda = cuda_apply.forward },
    save_inputs = { 1, 2 },
    backward = function(gradient, node)
        local input, tables = node.arguments[1], node.arguments[2]
        local gradient_state = tensor.state(gradient)
        if not layout_module.is_contiguous(gradient_state) then gradient = gradient:to(gradient:device()) end
        local result = tensor.empty(node.plan.shape, "cuda", "float32")
        cuda_apply.backward(tensor.state(result), node.plan, tensor.state(gradient),
            tensor.state(input), tensor.state(tables))
        return result
    end,
    higher_order = function(gradient, node)
        if not layout_module.is_contiguous(tensor.state(gradient)) then
            gradient = gradient:to(gradient:device())
        end
        return rotate_adjoint(gradient, node.arguments[2], node.plan)
    end,
    jvp = function(tangents, output, plan, _, tables)
        local tangent = tangents[1]
        if not tangent then return tensor.full_like(output, 0) end
        if not layout_module.is_contiguous(tensor.state(tangent)) then
            tangent = tangent:to(tangent:device())
        end
        return registry.call("rope_apply_cuda", tangent, tables, plan.width, plan.mode)
    end,
}

function rope.tables(length_or_positions, options)
    local config = options_for(options, table_options, "rope_tables")
    local width, theta = rotary_width(config.dims), base(config.base)
    local linear, yarn = scaling_plan(config)
    local format = config.dtype == nil and "float32" or config.dtype
    assert(format == "float32" or format == "float64",
        "rope_tables dtype must be float32 or float64")
    local format_code = format == "float64" and 1 or 0
    if type(length_or_positions) == "number" then
        local time = length_or_positions
        assert(time >= 0 and time < 2^53 and time % 1 == 0, "rope_tables length must be a nonnegative integer")
        local start = offset(config.position_offset, time)
        capture.require_eager("rope_tables with a length")
        local anchor = tensor.empty({ 0 }, device.normalize(config.device), format)
        return make_tables(anchor, width, theta, time, start, false, linear, yarn, format_code)
    end
    local positions, time = position_shape(length_or_positions)
    assert(config.position_offset == nil, "rope_tables positions and position_offset are mutually exclusive")
    assert(config.device == nil or device.normalize(config.device) == positions.buffer.device,
        "rope_tables positions must be on the requested device")
    return make_tables(length_or_positions, width, theta, time, 0, true, linear, yarn, format_code)
end

local function factors(input, config, state, width, batch, time, linear, yarn, format)
    local table_format = format == "float64" and "float64" or "float32"
    if config.tables ~= nil then
        assert(config.base == nil and config.positions == nil and config.position_offset == nil
            and config.scaling_factor == nil and config.scaling == nil,
            "rope tables already encode base and positions")
        local tables = tensor.state(config.tables)
        assert(tables and tables.buffer.dtype == table_format and tables.buffer.device == state.buffer.device,
            "rope tables must be a " .. table_format .. " tensor on the input device")
        local dims = tables.shape
        assert((#dims == 2 and dims[1] == time and dims[2] == width)
            or (#dims == 3 and dims[1] == batch and dims[2] == time and dims[3] == width),
            "rope tables must match the batch, time and rotary dimensions")
        return config.tables
    end
    local theta = base(config.base)
    if config.positions ~= nil then
        assert(config.position_offset == nil, "rope positions and position_offset are mutually exclusive")
        local positions, length = position_shape(config.positions)
        assert(positions.buffer.device == state.buffer.device, "rope positions must be on the input device")
        assert(length == time and (#positions.shape == 1 or positions.shape[1] == batch),
            "rope positions must match the input batch and time dimensions")
        return make_tables(config.positions, width, theta, time, 0, true, linear, yarn,
            table_format == "float64" and 1 or 0)
    end
    return make_tables(input, width, theta, time, offset(config.position_offset, time), false, linear, yarn,
        table_format == "float64" and 1 or 0)
end

function rope.apply(input, options)
    local config = options_for(options, apply_options, "rope")
    local state = tensor.state(input)
    assert(state and #state.shape == 4, "rope expects a [batch, heads, time, depth] tensor")
    local batch, heads, time, depth = unpack(state.shape)
    local format = state.buffer.dtype
    assert(format == "float32" or format == "float64" or format == "bfloat16",
        "rope expects float32, float64, or bfloat16 input")
    local layout = config.layout
    assert(layout == nil or layout == "half_split" or layout == "interleaved",
        "rope layout must be 'half_split' or 'interleaved'")
    local tables = tensor.state(config.tables)
    local width = config.dims
    if width == nil then width = tables and tables.shape[#tables.shape] or depth end
    width = rotary_width(width)
    assert(width <= depth, "rope dims must fit the input head width")
    local linear, yarn = scaling_plan(config)
    local coefficients = factors(input, config, state, width, batch, time, linear, yarn, format)
    if config.tables ~= nil and state.buffer.device == "cuda"
        and (state.buffer.dtype == "float32" or state.buffer.dtype == "bfloat16")
        and width == depth and state.count > 0
        and tensor.state(config.tables).buffer.device == state.buffer.device
        and layout_module.is_contiguous(tensor.state(config.tables))
        and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() then
        local mode = layout == "interleaved" and 1 or 0
        return registry.call("rope_apply_cuda", input, config.tables, width, mode)
    end
    if #coefficients:shape() == 2 then coefficients = op("stack_axis", coefficients, 1) end
    coefficients = op("stack_axis", coefficients, 2)
    local half = width / 2
    local cos = coefficients:slice(4, 1, half)
    local sin = coefficients:slice(4, half + 1, width)

    local prefix = width == depth and input or input:slice(4, 1, width)
    if format == "bfloat16" then prefix = prefix:cast("float32") end
    local interleaved = layout == "interleaved"
    local a = interleaved and prefix:slice(4, 1, width, 2) or prefix:slice(4, 1, half)
    local b = interleaved and prefix:slice(4, 2, width, 2) or prefix:slice(4, half + 1, width)
    local left, right = a * cos - b * sin, b * cos + a * sin
    local output
    if interleaved then
        output = joining.stack({ left, right }, 5):reshape({ batch, heads, time, width })
    else
        output = joining.concat({ left, right }, 4)
    end
    if format == "bfloat16" then output = output:cast("bfloat16") end
    if width == depth then return output end
    return joining.concat({ output, input:slice(4, width + 1, depth) }, 4)
end

return rope
