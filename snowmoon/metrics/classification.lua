-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.classification")
local cuda = require("snowmoon.backend.cuda.classification")
local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")
local order = require("snowmoon.ops.primitives.order")

local classification = {}
local methods = {}
local int64 = dtype.resolve("int64")

local function positive(value, name)
    assert(type(value) == "number" and value >= 1 and value < 2^53 and value % 1 == 0,
        name .. " must be a positive integer")
    return value
end

local function new(options, iou)
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "num_classes" or name == "axis" or name == "ignore_index"
            or (iou and name == "average") or (not iou and name == "top_k"),
            "unknown metric option: " .. tostring(name))
    end
    local classes = options.num_classes
    if iou or classes ~= nil then classes = positive(classes, "num_classes") end
    local axis = options.axis
    if axis ~= nil then axis = positive(axis, "axis") end
    local k = options.top_k == nil and 1 or positive(options.top_k, "top_k")
    assert(not classes or k <= classes, "top_k exceeds num_classes")
    local average = options.average == nil and "macro" or options.average
    assert(average == "macro" or average == "micro" or average == "none", "IoU average must be macro, micro, or none")
    local ignore = options.ignore_index
    if ignore ~= nil then ignore = int64.encode(ignore) end
    return setmetatable({ _iou = iou, _configured_classes = classes, _axis = axis, _k = k,
        _average = average, _ignore = ignore, _counts = {} }, { __index = methods })
end

local function packed(value, shape)
    local input = tensor.state(value)
    if layout.same_shape(input.shape, shape) and layout.is_contiguous(input) then return input end
    if not layout.is_contiguous(input) then value = value:clone({ memory_format = "contiguous" }) end
    return tensor.state(value:reshape(shape))
end

local function prediction_indices(metric, predictions, target)
    local input = tensor.state(predictions)
    local classes, k = metric._configured_classes or metric._classes, metric._k
    if dtype.is_integer(input.buffer.dtype) then
        assert(k == 1, "top_k > 1 requires logits")
        assert(classes, "num_classes is required for integer predictions")
        assert(layout.same_shape(input.shape, target.shape), "prediction IDs must match the target shape")
        return predictions, classes
    end

    assert(dtype.is_floating(input.buffer.dtype), "predictions must be logits or integer IDs")
    local rank = #input.shape
    assert(rank == #target.shape + 1, "logits must have one additional class axis")
    local axis = layout.index(metric._axis or rank, rank, "metric class axis")
    local outer, permutation = {}, {}
    for dimension, extent in ipairs(input.shape) do
        if dimension ~= axis then
            outer[#outer + 1], permutation[#permutation + 1] = extent, dimension
        end
    end
    assert(layout.same_shape(outer, target.shape), "target shape must match logits without the class axis")
    local width = input.shape[axis]
    assert(not classes or classes == width, "logits class count changed or does not match num_classes")
    assert(k <= width, "top_k exceeds the logits class count")
    local indices = order.top_indices(predictions:detach(), k, axis)
    if axis ~= rank then
        permutation[rank] = axis
        indices = indices:permute(permutation)
    end
    return indices, width
end

function methods:update(predictions, targets, options)
    capture.require_eager("updating a metric")
    replay.reject("updating a metric")
    assert(options == nil or type(options) == "table", "expected metric update options table")
    options = options or {}
    for name in pairs(options) do assert(name == "mask", "unknown metric update option: " .. tostring(name)) end
    local input, labels = tensor.state(predictions), tensor.state(targets)
    assert(input and labels and dtype.is_integer(labels.buffer.dtype), "metric expects predictions and integer targets")
    local device = labels.buffer.device
    assert(device == "cpu" or device == "cuda", "classification metrics are unavailable on " .. device)
    assert(input.buffer.device == device, "metric tensors must share a device")
    local mask = options.mask
    if mask ~= nil then
        local state = tensor.state(mask)
        assert(state and state.buffer.device == device and layout.same_shape(state.shape, labels.shape)
            and (state.buffer.dtype == "bool" or state.buffer.dtype == "float32"),
            "metric mask must be bool or float32 and match the target shape and device")
        mask = packed(mask:detach(), { labels.count })
    end

    local ids, classes = prediction_indices(self, predictions, labels)
    local samples, k = labels.count, self._k
    local size = self._iou and 2 + 3 * classes or 3
    local counts = tensor.full({ size }, 0, { device = device, dtype = "int64" })
    local backend = device == "cuda" and cuda or cpu
    backend(tensor.state(counts), packed(ids, { samples, k }), packed(targets, { samples }), mask,
        { k = k, classes = classes, ignore = self._ignore, iou = self._iou })
    local batch = counts:to_table()
    assert(batch[1] == 0, "metric target or predicted ID is outside the class range")
    local updated = {}
    for index, value in ipairs(batch) do
        local count = (self._counts[index] or 0) + tonumber(value)
        assert(count < 2^53, "metric count exceeds Lua's exact integer range")
        updated[index] = count
    end
    self._classes, self._counts = classes, updated
    return self
end

function methods:compute()
    local counts, total = self._counts, self._counts[2] or 0
    if not self._iou then return total == 0 and 0 or counts[3] / total end

    local classes = self._configured_classes
    local intersection, sum, present, values = 0, 0, 0, {}
    for index = 1, classes do
        local matched = counts[2 + 2 * classes + index] or 0
        local union = (counts[2 + index] or 0) + (counts[2 + classes + index] or 0) - matched
        local score = union > 0 and matched / union or 0
        values[index] = score
        if union > 0 then present, sum = present + 1, sum + score end
        intersection = intersection + matched
    end
    if self._average == "none" then return values end
    if self._average == "micro" then return total > 0 and intersection / (2 * total - intersection) or 0 end
    return present > 0 and sum / present or 0
end

function methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    self._counts, self._classes = {}, nil
    return self
end

function classification.accuracy(options) return new(options, false) end
function classification.iou(options) return new(options, true) end

return classification
