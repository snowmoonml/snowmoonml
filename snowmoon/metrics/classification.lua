-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.classification")
local cuda = require("snowmoon.backend.cuda.classification")
local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")
local common = require("snowmoon.metrics.common")
local order = require("snowmoon.ops.primitives.order")

local classification = {}
local methods = {}
local int64 = dtype.resolve("int64")

local function positive(value, name)
    assert(type(value) == "number" and value >= 1 and value < 2^53 and value % 1 == 0,
        name .. " must be a positive integer")
    return value
end

local kinds = { accuracy = true, iou = true, precision = true, recall = true, f1 = true,
    specificity = true, negative_predictive_value = true, false_positive_rate = true,
    false_negative_rate = true, fbeta = true, false_discovery_rate = true,
    false_omission_rate = true, hamming = true }

local function new(options, mode)
    assert(kinds[mode], "unknown classification metric mode")
    local per_class = mode ~= "accuracy" and mode ~= "hamming"
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    local top_k_supported = mode == "accuracy" or mode == "hamming" or mode == "precision" or mode == "recall"
        or mode == "specificity" or mode == "negative_predictive_value" or mode == "false_positive_rate"
        or mode == "false_negative_rate" or mode == "fbeta" or mode == "false_discovery_rate"
        or mode == "false_omission_rate"
    for name in pairs(options) do
        assert(name == "num_classes" or name == "axis" or name == "ignore_index"
            or (per_class and name == "average") or (top_k_supported and name == "top_k")
            or (mode == "fbeta" and name == "beta"),
            "unknown metric option: " .. tostring(name))
    end
    local classes = options.num_classes
    if per_class or classes ~= nil then classes = positive(classes, "num_classes") end
    local axis = options.axis
    if axis ~= nil then axis = positive(axis, "axis") end
    local k = options.top_k == nil and 1 or positive(options.top_k, "top_k")
    assert(not classes or k <= classes, "top_k exceeds num_classes")
    local beta = options.beta == nil and 1 or options.beta
    if mode == "fbeta" then
        assert(type(beta) == "number" and beta > 0 and beta < math.huge, "metric beta must be positive and finite")
    end
    local average = options.average == nil and "macro" or options.average
    assert(average == "macro" or average == "micro" or average == "none",
        "metric average must be macro, micro, or none")
    local ignore = options.ignore_index
    local ignore_raw = ignore
    if ignore ~= nil then ignore = int64.encode(ignore) end
    return setmetatable({ _mode = mode, _per_class = per_class, _configured_classes = classes, _axis = axis,
        _k = k, _average = average, _ignore = ignore, _ignore_raw = ignore_raw, _beta = beta, _counts = {} },
        { __index = methods })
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
    for name in pairs(options) do
        assert(name == "mask" or name == "sample_weight", "unknown metric update option: " .. tostring(name))
    end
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
    local size = self._per_class and 2 + 3 * classes or 3
    if options.sample_weight ~= nil then
        local weights = common.sample_weights(options.sample_weight, labels, device)
        local mask_flags = common.mask_flags(options.mask, labels, device)
        local label_table = common.target_labels(targets, device)
        local id_table = ids:contiguous():to_table({ flat = true })
        local active = common.active_indices(label_table, mask_flags, self._ignore_raw)
        local increments = {}
        for index = 1, size do increments[index] = 0 end
        for _, sample in ipairs(active) do
            local weight = weights[sample]
            if weight > 0 then
                local label = label_table[sample]
                assert(label >= 1 and label <= classes and label % 1 == 0,
                    "metric target or predicted ID is outside the class range")
                local first = (sample - 1) * k + 1
                local match = false
                for offset = 0, k - 1 do
                    local id = tonumber(id_table[first + offset])
                    assert(id >= 1 and id <= classes and id % 1 == 0,
                        "metric target or predicted ID is outside the class range")
                    if id == label then match = true end
                end
                increments[2] = increments[2] + weight
                if self._per_class then
                    increments[2 + label] = increments[2 + label] + weight
                    for offset = 0, k - 1 do
                        local id = tonumber(id_table[first + offset])
                        increments[2 + classes + id] = increments[2 + classes + id] + weight
                    end
                    if match then increments[2 + 2 * classes + label] = increments[2 + 2 * classes + label] + weight end
                elseif match then
                    increments[3] = increments[3] + weight
                end
            end
        end
        local updated = {}
        for index = 1, size do
            local count = (self._counts[index] or 0) + increments[index]
            assert(count == count and math.abs(count) < math.huge, "metric count must remain finite")
            updated[index] = count
        end
        self._classes, self._counts = classes, updated
        return self
    end
    local counts = tensor.full({ size }, 0, { device = device, dtype = "int64" })
    local backend = device == "cuda" and cuda or cpu
    backend(tensor.state(counts), packed(ids, { samples, k }), packed(targets, { samples }), mask,
        { k = k, classes = classes, ignore = self._ignore, iou = self._per_class })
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
    if self._mode == "accuracy" then return total == 0 and 0 or counts[3] / total end
    if self._mode == "hamming" then return total == 0 and 0 or 1 - counts[3] / total end

    local classes = self._configured_classes
    local total_truth, total_predicted, total_matched = 0, 0, 0
    local present, sum, values = 0, 0, {}
    for index = 1, classes do
        local truth = counts[2 + index] or 0
        local predicted = counts[2 + classes + index] or 0
        local matched = counts[2 + 2 * classes + index] or 0
        total_truth, total_predicted, total_matched =
            total_truth + truth, total_predicted + predicted, total_matched + matched
        local union = truth + predicted - matched
        local score
        if self._mode == "iou" then
            score = union > 0 and matched / union or 0
        elseif self._mode == "precision" then
            score = predicted > 0 and matched / predicted or 0
        elseif self._mode == "recall" then
            score = truth > 0 and matched / truth or 0
        elseif self._mode == "specificity" then
            local negatives = total - truth
            score = negatives > 0 and (negatives - (predicted - matched)) / negatives or 0
        elseif self._mode == "negative_predictive_value" then
            local negative_predictions = total - predicted
            score = negative_predictions > 0 and (total - truth - predicted + matched) / negative_predictions or 0
        elseif self._mode == "false_positive_rate" then
            local negatives = total - truth
            score = negatives > 0 and (predicted - matched) / negatives or 0
        elseif self._mode == "false_negative_rate" then
            score = truth > 0 and (truth - matched) / truth or 0
        elseif self._mode == "fbeta" then
            local squared = self._beta * self._beta
            local denominator = (1 + squared) * matched + squared * (truth - matched) + (predicted - matched)
            score = denominator > 0 and (1 + squared) * matched / denominator or 0
        elseif self._mode == "false_discovery_rate" then
            score = predicted > 0 and (predicted - matched) / predicted or 0
        elseif self._mode == "false_omission_rate" then
            local negative_predictions = total - predicted
            score = negative_predictions > 0 and (truth - matched) / negative_predictions or 0
        else
            local denominator = truth + predicted
            score = denominator > 0 and 2 * matched / denominator or 0
        end
        values[index] = score
        if union > 0 then present, sum = present + 1, sum + score end
    end
    if self._average == "none" then return values end
    if self._average == "micro" then
        if total == 0 then return 0 end
        if self._mode == "iou" then
            local union = total_truth + total_predicted - total_matched
            return union > 0 and total_matched / union or 0
        elseif self._mode == "precision" then
            return total_predicted > 0 and total_matched / total_predicted or 0
        elseif self._mode == "recall" then
            return total_truth > 0 and total_matched / total_truth or 0
        elseif self._mode == "specificity" then
            local negatives = classes * total - total_truth
            local false_positives = total_predicted - total_matched
            return negatives > 0 and (negatives - false_positives) / negatives or 0
        elseif self._mode == "negative_predictive_value" then
            local negative_predictions = classes * total - total_predicted
            return negative_predictions > 0
                and (classes * total - total_truth - total_predicted + total_matched) / negative_predictions or 0
        elseif self._mode == "false_positive_rate" then
            local negatives = classes * total - total_truth
            local false_positives = total_predicted - total_matched
            return negatives > 0 and false_positives / negatives or 0
        elseif self._mode == "false_negative_rate" then
            return total_truth > 0 and (total_truth - total_matched) / total_truth or 0
        elseif self._mode == "fbeta" then
            local squared = self._beta * self._beta
            local denominator = (1 + squared) * total_matched + squared * (total_truth - total_matched)
                + (total_predicted - total_matched)
            return denominator > 0 and (1 + squared) * total_matched / denominator or 0
        elseif self._mode == "false_discovery_rate" then
            return total_predicted > 0 and (total_predicted - total_matched) / total_predicted or 0
        elseif self._mode == "false_omission_rate" then
            local negative_predictions = classes * total - total_predicted
            return negative_predictions > 0 and (total_truth - total_matched) / negative_predictions or 0
        end
        local denominator = total_truth + total_predicted
        return denominator > 0 and 2 * total_matched / denominator or 0
    end
    return present > 0 and sum / present or 0
end

function methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    self._counts, self._classes = {}, nil
    return self
end

function classification.accuracy(options) return new(options, "accuracy") end
function classification.iou(options) return new(options, "iou") end
function classification.precision(options) return new(options, "precision") end
function classification.recall(options) return new(options, "recall") end
function classification.f1(options) return new(options, "f1") end
function classification.specificity(options) return new(options, "specificity") end
function classification.negative_predictive_value(options) return new(options, "negative_predictive_value") end
function classification.false_positive_rate(options) return new(options, "false_positive_rate") end
function classification.false_negative_rate(options) return new(options, "false_negative_rate") end
function classification.fbeta(options) return new(options, "fbeta") end
function classification.false_discovery_rate(options) return new(options, "false_discovery_rate") end
function classification.false_omission_rate(options) return new(options, "false_omission_rate") end

function classification.hamming(options) return new(options, "hamming") end

return classification
