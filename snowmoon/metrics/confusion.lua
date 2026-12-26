-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local common = require("snowmoon.metrics.common")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local confusion = {}
local methods = {}

local option_fields = { num_classes = true, axis = true, ignore_index = true, normalize = true, labels = true }

local function new(options)
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    for name in pairs(options) do
        assert(option_fields[name], "unknown metric option: " .. tostring(name))
    end
    local classes = common.positive_integer(options.num_classes, "num_classes")
    local axis = options.axis
    if axis ~= nil then axis = common.positive_integer(axis, "axis") end
    local ignore = options.ignore_index
    if ignore ~= nil then ignore = common.integer(ignore, "ignore_index") end
    local normalize = options.normalize
    if normalize == nil then normalize = "none" end
    assert(normalize == "none" or normalize == "true" or normalize == "pred" or normalize == "all",
        "confusion matrix normalize must be none, true, pred, or all")
    local mapping, size = {}, classes
    if options.labels ~= nil then
        assert(type(options.labels) == "table", "confusion matrix labels must be a dense array of class IDs")
        local count = 0
        for key in pairs(options.labels) do
            assert(type(key) == "number" and key >= 1 and key <= #options.labels and key % 1 == 0,
                "confusion matrix labels must be a dense array of class IDs")
            count = count + 1
        end
        assert(count == #options.labels and count > 0, "confusion matrix labels must be a non-empty dense array")
        size = count
        mapping = {}
        for index = 1, count do
            local id = common.positive_integer(options.labels[index], "labels[" .. index .. "]")
            assert(id <= classes, "confusion matrix label ID is outside the class range")
            assert(mapping[id] == nil, "confusion matrix labels must be unique")
            mapping[id] = index
        end
    else
        for index = 1, classes do mapping[index] = index end
    end
    local counts = {}
    for index = 1, size * size do counts[index] = 0 end
    return setmetatable({
        _classes = classes, _size = size, _mapping = mapping, _axis = axis, _ignore = ignore,
        _normalize = normalize, _counts = counts,
    }, { __index = methods })
end

function methods:update(predictions, targets, options)
    capture.require_eager("updating a metric")
    replay.reject("updating a metric")
    assert(options == nil or type(options) == "table", "expected metric update options table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "mask" or name == "sample_weight", "unknown metric update option: " .. tostring(name))
    end
    local target_state = tensor.state(targets)
    assert(target_state and dtype.is_integer(target_state.buffer.dtype),
        "metric expects predictions and integer targets")
    local device = common.validate_metric_device(target_state.buffer.device)
    local input_state = tensor.state(predictions)
    assert(input_state, "confusion matrix expects predictions and integer targets")
    assert(input_state.buffer.device == device, "metric tensors must share a device")
    local labels = common.target_labels(targets, device)
    local mask = common.mask_flags(options.mask, target_state, device)
    local weights = common.sample_weights(options.sample_weight, target_state, device)
    local active = common.active_indices(labels, mask, self._ignore)

    local predicted
    if dtype.is_integer(input_state.buffer.dtype) then
        assert(layout.same_shape(input_state.shape, target_state.shape), "prediction IDs must match the target shape")
        predicted = predictions:to_table({ flat = true })
    else
        assert(dtype.is_floating(input_state.buffer.dtype), "predictions must be logits or integer IDs")
        local rank = #input_state.shape
        assert(rank == #target_state.shape + 1, "logits must have one additional class axis")
        local axis = layout.index(self._axis or rank, rank, "metric class axis")
        local outer = {}
        for dimension = 1, rank do
            if dimension ~= axis then outer[#outer + 1] = input_state.shape[dimension] end
        end
        assert(layout.same_shape(outer, target_state.shape),
            "target shape must match logits without the class axis")
        assert(input_state.shape[axis] == self._classes, "logits class count does not match num_classes")
        local indices = predictions:argmax(axis, false)
        predicted = indices:to_table({ flat = true })
    end

    local classes = self._classes
    local increments = {}
    for _, index in ipairs(active) do
        local weight = weights and weights[index] or 1
        if weight > 0 then
            local label = labels[index]
            local predicted_id = tonumber(predicted[index])
            assert(label >= 1 and label <= classes and predicted_id >= 1 and predicted_id <= classes
                and predicted_id % 1 == 0, "metric target or predicted ID is outside the class range")
            local label_slot, predicted_slot = self._mapping[label], self._mapping[predicted_id]
            if label_slot and predicted_slot then
                local key = (label_slot - 1) * self._size + predicted_slot
                increments[key] = (increments[key] or 0) + weight
            end
        end
    end
    for key, increment in pairs(increments) do
        local total = self._counts[key] + increment
        assert(total == total and math.abs(total) < math.huge,
            "confusion matrix count must remain finite")
        self._counts[key] = total
    end
    return self
end

function methods:compute()
    local classes = self._size
    local matrix, row_sums, column_sums, total = {}, {}, {}, 0
    for row = 1, classes do
        local values = {}
        local row_sum = 0
        for column = 1, classes do
            local count = self._counts[(row - 1) * classes + column]
            values[column] = count
            row_sum = row_sum + count
            column_sums[column] = (column_sums[column] or 0) + count
            total = total + count
        end
        matrix[row] = values
        row_sums[row] = row_sum
    end
    if self._normalize == "none" then return matrix end
    for row = 1, classes do
        for column = 1, classes do
            local count = matrix[row][column]
            local value
            if self._normalize == "true" then
                value = row_sums[row] > 0 and count / row_sums[row] or 0
            elseif self._normalize == "pred" then
                value = column_sums[column] > 0 and count / column_sums[column] or 0
            else
                value = total > 0 and count / total or 0
            end
            matrix[row][column] = value
        end
    end
    return matrix
end

function methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    local total = self._size * self._size
    local counts = {}
    for index = 1, total do counts[index] = 0 end
    self._counts = counts
    return self
end

function confusion.confusion_matrix(options)
    return new(options)
end

return confusion
