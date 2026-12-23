-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local tensor = require("snowmoon.core.tensor")

local common = {}

function common.positive_integer(value, name)
    assert(type(value) == "number" and value == value and value >= 1 and value < 2^53 and value % 1 == 0,
        name .. " must be a positive integer")
    return value
end

function common.integer(value, name)
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge
        and value < 2^53 and value > -2^53 and value % 1 == 0,
        name .. " must be an exact integer")
    return value
end

function common.packed(value, shape)
    local input = tensor.state(value)
    if layout.same_shape(input.shape, shape) and layout.is_contiguous(input) then return value end
    if not layout.is_contiguous(input) then value = value:clone({ memory_format = "contiguous" }) end
    return value:reshape(shape)
end

function common.validate_metric_device(device)
    assert(device == "cpu" or device == "cuda", "classification metrics are unavailable on " .. device)
    return device
end

function common.target_labels(targets, device)
    local state = tensor.state(targets)
    assert(state and dtype.is_integer(state.buffer.dtype), "metric expects predictions and integer targets")
    assert(state.buffer.device == device, "metric tensors must share a device")
    local raw = targets:to_table({ flat = true })
    local labels = {}
    for index = 1, state.count do labels[index] = tonumber(raw[index]) end
    return labels, state
end

function common.mask_flags(mask, labels_state, device)
    if mask == nil then return nil end
    local state = tensor.state(mask)
    assert(state and state.buffer.device == device and layout.same_shape(state.shape, labels_state.shape)
        and (state.buffer.dtype == "bool" or state.buffer.dtype == "float32"),
        "metric mask must be bool or float32 and match the target shape and device")
    local flat = common.packed(mask:detach(), { labels_state.count }):to_table({ flat = true })
    local flags = {}
    local boolean = state.buffer.dtype == "bool"
    for index = 1, labels_state.count do
        if boolean then
            flags[index] = flat[index] == true
        else
            flags[index] = flat[index] ~= 0
        end
    end
    return flags
end

function common.sample_weights(value, target_state, device)
    if value == nil then return nil end
    local state = tensor.state(value)
    assert(state and state.buffer.device == device and layout.same_shape(state.shape, target_state.shape)
        and (dtype.is_floating(state.buffer.dtype) or dtype.is_integer(state.buffer.dtype)),
        "metric sample_weight must be a numeric tensor matching the target shape and device")
    local flat = common.packed(value:detach(), { target_state.count }):to_table({ flat = true })
    local weights = {}
    for index = 1, target_state.count do
        local weight = tonumber(flat[index])
        assert(weight == weight and math.abs(weight) < math.huge and weight >= 0,
            "metric sample_weight must be finite and non-negative")
        weights[index] = weight
    end
    return weights
end

function common.active_indices(labels, mask_flags, ignore_index)
    local active = {}
    for index = 1, #labels do
        local keep = ignore_index == nil or labels[index] ~= ignore_index
        if keep and mask_flags ~= nil then keep = mask_flags[index] end
        if keep then active[#active + 1] = index end
    end
    return active
end

return common
