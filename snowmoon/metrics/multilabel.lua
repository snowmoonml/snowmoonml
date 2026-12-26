-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local common = require("snowmoon.metrics.common")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local multilabel = {}
local methods = {}

local option_fields = {
    num_labels = true, threshold = true, from_logits = true, average = true,
    ignore_index = true, zero_division = true, beta = true,
}
local averages = { micro = true, macro = true, weighted = true, samples = true, none = true }
local accuracy_averages = { micro = true, macro = true, weighted = true, none = true }
local modes = { accuracy = true, precision = true, recall = true, f1 = true, iou = true, hamming = true, fbeta = true }

local function new(options, mode)
    assert(modes[mode], "unknown multilabel metric mode")
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    for name in pairs(options) do
        assert(option_fields[name] and (name ~= "beta" or mode == "fbeta"),
            "unknown metric option: " .. tostring(name))
    end
    local labels = common.positive_integer(options.num_labels, "num_labels")
    local zero_division = options.zero_division
    if zero_division == nil or zero_division == "warn" then zero_division = 0 end
    assert(zero_division == 0 or zero_division == 1,
        "multilabel zero_division must be 0, 1, or 'warn'")
    local beta = 1
    if mode == "fbeta" then
        beta = options.beta
        if beta == nil then beta = 1 end
        assert(type(beta) == "number" and beta > 0 and beta < math.huge,
            "multilabel_fbeta beta must be positive and finite")
    end
    local threshold = options.threshold
    if threshold == nil then threshold = 0.5 end
    assert(type(threshold) == "number" and threshold == threshold
        and math.abs(threshold) < math.huge and threshold >= 0 and threshold <= 1,
        "multilabel threshold must be a number in [0, 1]")
    local from_logits = options.from_logits
    assert(from_logits == nil or type(from_logits) == "boolean",
        "multilabel from_logits must be nil or boolean")
    local average = options.average
    if average == nil then average = mode == "hamming" and "micro" or "macro" end
    local allowed = mode == "accuracy" and accuracy_averages or averages
    assert(type(average) == "string" and allowed[average],
        mode == "accuracy" and "multilabel_accuracy average must be micro, macro, weighted, or none"
        or "multilabel metric average must be micro, macro, weighted, samples, or none")
    local ignore = options.ignore_index
    if ignore ~= nil then ignore = common.integer(ignore, "ignore_index") end
    local tp, fp, tn, fn = {}, {}, {}, {}
    for class = 1, labels do tp[class], fp[class], tn[class], fn[class] = 0, 0, 0, 0 end
    return setmetatable({
        _mode = mode, _labels = labels, _threshold = threshold, _from_logits = from_logits,
        _average = average, _ignore = ignore, _tp = tp, _fp = fp, _tn = tn, _fn = fn,
        _zero_division = zero_division, _beta = beta,
        _sample_sum = 0, _sample_weight = 0,
    }, { __index = methods })
end

local function sigmoid(value)
    if value >= 0 then
        local exp = math.exp(-value)
        return 1 / (1 + exp)
    end
    local exp = math.exp(value)
    return exp / (1 + exp)
end

local function ratio(numerator, denominator, zero)
    return denominator > 0 and numerator / denominator or (zero or 0)
end

local function score(mode, tp, fp, tn, fn, zero, beta)
    if mode == "accuracy" then return ratio(tp + tn, tp + tn + fp + fn, zero) end
    if mode == "precision" then return ratio(tp, tp + fp, zero) end
    if mode == "recall" then return ratio(tp, tp + fn, zero) end
    if mode == "f1" then return ratio(2 * tp, 2 * tp + fp + fn, zero) end
    if mode == "hamming" then return ratio(fp + fn, tp + fp + tn + fn, zero) end
    if mode == "fbeta" then
        local factor = (beta or 1) * (beta or 1)
        return ratio((1 + factor) * tp, (1 + factor) * tp + factor * fn + fp, zero)
    end
    return ratio(tp, tp + fp + fn, zero)
end

local function raw_indicator(raw, boolean)
    if boolean then return raw and 1 or 0 end
    return tonumber(raw)
end

local function prefix_weights(value, target_state, prefix_shape, prefix_count, device)
    if value == nil then return nil end
    local state = tensor.state(value)
    assert(state and state.buffer.device == device and layout.same_shape(state.shape, prefix_shape)
        and (dtype.is_floating(state.buffer.dtype) or dtype.is_integer(state.buffer.dtype)),
        "multilabel sample_weight must be a numeric tensor matching the target sample shape and device")
    local flat = common.packed(value:detach(), { prefix_count }):to_table({ flat = true })
    local weights = {}
    for index = 1, prefix_count do
        local weight = tonumber(flat[index])
        assert(weight == weight and math.abs(weight) < math.huge and weight >= 0,
            "metric sample_weight must be finite and non-negative")
        weights[index] = weight
    end
    return weights
end

local function update_samplewise(metric, targets, predictions, active_count, weights, prefix_count)
    local tp, fp, fn = {}, {}, {}
    for index = 1, active_count do
        local target, predicted, sample = targets[index], predictions[index], nil
        -- active_count is the number of active elements; each entry also carries its sample index.
        sample = targets.sample[index]
        if target == 1 then
            if predicted then tp[sample] = (tp[sample] or 0) + 1
            else fn[sample] = (fn[sample] or 0) + 1 end
        elseif predicted then
            fp[sample] = (fp[sample] or 0) + 1
        end
    end
    local sum, weight_sum = metric._sample_sum, metric._sample_weight
    for sample = 1, prefix_count do
        local total = (tp[sample] or 0) + (fp[sample] or 0) + (fn[sample] or 0)
        if total > 0 then
            local weight = weights and weights[sample] or 1
            if weight > 0 then
                local value = score(metric._mode, tp[sample] or 0, fp[sample] or 0, 0, fn[sample] or 0, metric._zero_division, metric._beta)
                sum = sum + value * weight
                weight_sum = weight_sum + weight
            end
        end
    end
    metric._sample_sum, metric._sample_weight = sum, weight_sum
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
    assert(target_state and (dtype.is_integer(target_state.buffer.dtype) or target_state.buffer.dtype == "bool"),
        "multilabel metric expects integer or bool indicator targets")
    local device = common.validate_metric_device(target_state.buffer.device)
    local prediction_state = tensor.state(predictions)
    assert(prediction_state, "multilabel metric expects predictions matching the target shape")
    assert(prediction_state.buffer.device == device, "metric tensors must share a device")
    assert(layout.same_shape(prediction_state.shape, target_state.shape),
        "multilabel predictions must match the target shape")
    local rank = #target_state.shape
    assert(rank >= 2, "multilabel targets must have a sample prefix and a trailing label axis")
    local labels = self._labels
    assert(target_state.shape[rank] == labels,
        "multilabel target label axis must equal num_labels")
    local prediction_kind
    local prediction_dtype = prediction_state.buffer.dtype
    if dtype.is_floating(prediction_dtype) then prediction_kind = "float"
    elseif dtype.is_integer(prediction_dtype) or prediction_dtype == "bool" then prediction_kind = "indicator"
    else error("multilabel predictions must be floating-point scores or integer/bool indicators", 2) end
    if prediction_kind == "indicator" and self._from_logits ~= nil then
        error("multilabel from_logits requires floating-point predictions", 2)
    end
    local prefix_shape = {}
    for dimension = 1, rank - 1 do prefix_shape[dimension] = target_state.shape[dimension] end
    local prefix_count = 1
    for _, extent in ipairs(prefix_shape) do prefix_count = prefix_count * extent end
    local mask = common.mask_flags(options.mask, target_state, device)
    local weights = prefix_weights(options.sample_weight, target_state, prefix_shape, prefix_count, device)
    local target_boolean = target_state.buffer.dtype == "bool"
    local prediction_boolean = prediction_dtype == "bool"
    local target_raw = targets:to_table({ flat = true })
    local prediction_raw = predictions:to_table({ flat = true })
    local active = {}
    local count = target_state.count
    for index = 1, count do
        local sample = math.floor((index - 1) / labels) + 1
        local weight = weights and weights[sample] or 1
        if weight > 0 and (mask == nil or mask[index]) then
            local target = raw_indicator(target_raw[index], target_boolean)
            if self._ignore == nil or target ~= self._ignore then
                assert(target == 0 or target == 1, "multilabel targets must contain only 0 and 1")
                active[#active + 1] = {
                    index = index, sample = sample, target = target,
                    raw = prediction_raw[index], boolean = prediction_boolean,
                }
            end
        end
    end
    -- Validate predictions on active elements before mutating any metric state.
    local use_logits = false
    if prediction_kind == "float" then
        local configured = self._from_logits
        if configured ~= nil then use_logits = configured
        else
            for _, item in ipairs(active) do
                local value = tonumber(item.raw)
                assert(value == value and math.abs(value) < math.huge,
                    "multilabel prediction scores must be finite")
                if value < 0 or value > 1 then use_logits = true end
            end
        end
        for _, item in ipairs(active) do
            local value = tonumber(item.raw)
            assert(value == value and math.abs(value) < math.huge,
                "multilabel prediction scores must be finite")
            if not use_logits then
                assert(value >= 0 and value <= 1,
                    "multilabel probabilities must be in [0, 1] when from_logits=false")
                item.predicted = value > self._threshold
            else
                item.predicted = sigmoid(value) > self._threshold
            end
        end
    else
        for _, item in ipairs(active) do
            local value = raw_indicator(item.raw, item.boolean)
            assert(value == 0 or value == 1,
                "multilabel indicator predictions must contain only 0 and 1")
            item.predicted = value == 1
        end
    end
    if self._average == "samples" then
        local targets_active, predictions_active = {}, {}
        for index = 1, #active do
            targets_active[index] = active[index].target
            predictions_active[index] = active[index].predicted
        end
        targets_active.sample = {}
        for index = 1, #active do targets_active.sample[index] = active[index].sample end
        update_samplewise(self, targets_active, predictions_active, #active, weights, prefix_count)
        return self
    end
    local tp_inc, fp_inc, tn_inc, fn_inc = {}, {}, {}, {}
    for index = 1, labels do tp_inc[index], fp_inc[index], tn_inc[index], fn_inc[index] = 0, 0, 0, 0 end
    for _, item in ipairs(active) do
        local label = ((item.index - 1) % labels) + 1
        local weight = weights and weights[item.sample] or 1
        local target, predicted = item.target, item.predicted
        if target == 1 then
            if predicted then tp_inc[label] = tp_inc[label] + weight
            else fn_inc[label] = fn_inc[label] + weight end
        elseif predicted then
            fp_inc[label] = fp_inc[label] + weight
        else
            tn_inc[label] = tn_inc[label] + weight
        end
    end
    for label = 1, labels do
        local tp = self._tp[label] + tp_inc[label]
        local fp = self._fp[label] + fp_inc[label]
        local tn = self._tn[label] + tn_inc[label]
        local fn = self._fn[label] + fn_inc[label]
        assert(tp == tp and math.abs(tp) < math.huge and fp == fp and math.abs(fp) < math.huge
            and tn == tn and math.abs(tn) < math.huge and fn == fn and math.abs(fn) < math.huge,
            "multilabel count must remain finite")
        self._tp[label], self._fp[label], self._tn[label], self._fn[label] = tp, fp, tn, fn
    end
    return metric
end

function methods:compute()
    capture.require_eager("computing a metric")
    replay.reject("computing a metric")
    if self._average == "samples" then
        return self._sample_weight > 0 and self._sample_sum / self._sample_weight or 0
    end
    local labels = self._labels
    local values = {}
    for label = 1, labels do
        values[label] = score(self._mode, self._tp[label], self._fp[label], self._tn[label], self._fn[label], self._zero_division, self._beta)
    end
    if self._average == "none" then return values end
    if self._average == "micro" then
        local tp, fp, tn, fn = 0, 0, 0, 0
        for label = 1, labels do
            tp, fp, tn, fn = tp + self._tp[label], fp + self._fp[label],
                tn + self._tn[label], fn + self._fn[label]
        end
        return score(self._mode, tp, fp, tn, fn, self._zero_division, self._beta)
    end
    if self._average == "macro" then
        local sum = 0
        for label = 1, labels do sum = sum + values[label] end
        return labels > 0 and sum / labels or 0
    end
    local sum, weight_sum = 0, 0
    for label = 1, labels do
        local support = self._tp[label] + self._fn[label]
        sum = sum + values[label] * support
        weight_sum = weight_sum + support
    end
    return weight_sum > 0 and sum / weight_sum or 0
end

function methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    for label = 1, self._labels do
        self._tp[label], self._fp[label], self._tn[label], self._fn[label] = 0, 0, 0, 0
    end
    self._sample_sum, self._sample_weight = 0, 0
    return self
end

local function constructor(mode)
    return function(options) return new(options, mode) end
end

multilabel.multilabel_accuracy = constructor("accuracy")
multilabel.multilabel_precision = constructor("precision")
multilabel.multilabel_recall = constructor("recall")
multilabel.multilabel_f1 = constructor("f1")
multilabel.multilabel_iou = constructor("iou")
multilabel.multilabel_hamming = constructor("hamming")
multilabel.multilabel_fbeta = constructor("fbeta")

local subset_methods = {}

local function subset_option(options)
    if options == nil then options = {} end
    assert(type(options) == "table", "expected metric options table")
    for name in pairs(options) do
        assert(name == "num_labels" or name == "threshold" or name == "from_logits" or name == "ignore_index",
            "unknown metric option: " .. tostring(name))
    end
    local labels = common.positive_integer(options.num_labels, "num_labels")
    local threshold = options.threshold
    if threshold == nil then threshold = 0.5 end
    assert(type(threshold) == "number" and threshold == threshold
        and math.abs(threshold) < math.huge and threshold >= 0 and threshold <= 1,
        "multilabel threshold must be a number in [0, 1]")
    assert(options.from_logits == nil or type(options.from_logits) == "boolean",
        "multilabel from_logits must be nil or boolean")
    local ignore = options.ignore_index
    if ignore ~= nil then ignore = common.integer(ignore, "ignore_index") end
    return labels, threshold, options.from_logits, ignore
end

function subset_methods:update(predictions, targets, options)
    capture.require_eager("updating a metric")
    replay.reject("updating a metric")
    assert(options == nil or type(options) == "table", "expected metric update options table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "mask" or name == "sample_weight", "unknown metric update option: " .. tostring(name))
    end
    local target_state = tensor.state(targets)
    assert(target_state and (dtype.is_integer(target_state.buffer.dtype) or target_state.buffer.dtype == "bool"),
        "multilabel metric expects integer or bool indicator targets")
    local device = common.validate_metric_device(target_state.buffer.device)
    local prediction_state = tensor.state(predictions)
    assert(prediction_state, "multilabel metric expects predictions matching the target shape")
    assert(prediction_state.buffer.device == device, "metric tensors must share a device")
    assert(layout.same_shape(prediction_state.shape, target_state.shape),
        "multilabel predictions must match the target shape")
    local rank = #target_state.shape
    assert(rank >= 2, "multilabel targets must have a sample prefix and a trailing label axis")
    local labels = self._labels
    assert(target_state.shape[rank] == labels, "multilabel target label axis must equal num_labels")
    local prediction_dtype = prediction_state.buffer.dtype
    local floating = dtype.is_floating(prediction_dtype)
    assert(floating or dtype.is_integer(prediction_dtype) or prediction_dtype == "bool",
        "multilabel predictions must be floating-point scores or integer/bool indicators")
    if not floating and self._from_logits ~= nil then
        error("multilabel from_logits requires floating-point predictions", 2)
    end
    local prefix_shape = {}
    for dimension = 1, rank - 1 do prefix_shape[dimension] = target_state.shape[dimension] end
    local prefix_count = 1
    for _, extent in ipairs(prefix_shape) do prefix_count = prefix_count * extent end
    local mask = common.mask_flags(options.mask, target_state, device)
    local weights = prefix_weights(options.sample_weight, target_state, prefix_shape, prefix_count, device)
    local target_boolean = target_state.buffer.dtype == "bool"
    local prediction_boolean = prediction_dtype == "bool"
    local target_raw = targets:to_table({ flat = true })
    local prediction_raw = predictions:to_table({ flat = true })
    local active = {}
    for index = 1, target_state.count do
        local sample = math.floor((index - 1) / labels) + 1
        local weight = weights and weights[sample] or 1
        if weight > 0 and (mask == nil or mask[index]) then
            local target = raw_indicator(target_raw[index], target_boolean)
            if self._ignore == nil or target ~= self._ignore then
                assert(target == 0 or target == 1, "multilabel targets must contain only 0 and 1")
                active[#active + 1] = { sample = sample, target = target,
                    raw = prediction_raw[index], boolean = prediction_boolean }
            end
        end
    end
    local use_logits = false
    if floating then
        if self._from_logits ~= nil then use_logits = self._from_logits
        else
            for _, item in ipairs(active) do
                local value = tonumber(item.raw)
                assert(value == value and math.abs(value) < math.huge,
                    "multilabel prediction scores must be finite")
                if value < 0 or value > 1 then use_logits = true end
            end
        end
        for _, item in ipairs(active) do
            local value = tonumber(item.raw)
            assert(value == value and math.abs(value) < math.huge,
                "multilabel prediction scores must be finite")
            if not use_logits then
                assert(value >= 0 and value <= 1,
                    "multilabel probabilities must be in [0, 1] when from_logits=false")
                item.predicted = value > self._threshold
            else
                item.predicted = sigmoid(value) > self._threshold
            end
        end
    else
        for _, item in ipairs(active) do
            local value = raw_indicator(item.raw, item.boolean)
            assert(value == 0 or value == 1,
                "multilabel indicator predictions must contain only 0 and 1")
            item.predicted = value == 1
        end
    end
    local has_active, mismatch = {}, {}
    for _, item in ipairs(active) do
        has_active[item.sample] = true
        if (item.target == 1) ~= item.predicted then mismatch[item.sample] = true end
    end
    local added_correct, added_weight = 0, 0
    for sample = 1, prefix_count do
        if has_active[sample] then
            local weight = weights and weights[sample] or 1
            if weight > 0 then
                added_weight = added_weight + weight
                if not mismatch[sample] then added_correct = added_correct + weight end
            end
        end
    end
    self._correct = self._correct + added_correct
    self._weight = self._weight + added_weight
    return self
end

function subset_methods:compute()
    capture.require_eager("computing a metric")
    replay.reject("computing a metric")
    return self._weight > 0 and self._correct / self._weight or 0
end

function subset_methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    self._correct, self._weight = 0, 0
    return self
end

function multilabel.multilabel_subset_accuracy(options)
    local labels, threshold, from_logits, ignore = subset_option(options)
    return setmetatable({ _labels = labels, _threshold = threshold, _from_logits = from_logits,
        _ignore = ignore, _correct = 0, _weight = 0 }, { __index = subset_methods })
end


local confusion_methods = {}

local function confusion_option(options)
    if options == nil then options = {} end
    assert(type(options) == "table", "expected metric options table")
    for name in pairs(options) do
        assert(name == "num_labels" or name == "threshold" or name == "from_logits"
            or name == "ignore_index" or name == "labels" or name == "samplewise",
            "unknown metric option: " .. tostring(name))
    end
    local num_labels = common.positive_integer(options.num_labels, "num_labels")
    local threshold = options.threshold
    if threshold == nil then threshold = 0.5 end
    assert(type(threshold) == "number" and threshold == threshold
        and math.abs(threshold) < math.huge and threshold >= 0 and threshold <= 1,
        "multilabel threshold must be a number in [0, 1]")
    assert(options.from_logits == nil or type(options.from_logits) == "boolean",
        "multilabel from_logits must be nil or boolean")
    local ignore = options.ignore_index
    if ignore ~= nil then ignore = common.integer(ignore, "ignore_index") end
    local samplewise = options.samplewise
    if samplewise == nil then samplewise = false end
    assert(type(samplewise) == "boolean",
        "multilabel_confusion_matrix samplewise must be a boolean")
    local selected, mapping = {}, {}
    if options.labels ~= nil then
        assert(type(options.labels) == "table" and getmetatable(options.labels) == nil,
            "multilabel_confusion_matrix labels must be a dense array")
        local count = 0
        for key in pairs(options.labels) do
            assert(type(key) == "number" and key >= 1 and key <= #options.labels and key % 1 == 0,
                "multilabel_confusion_matrix labels must be a dense array")
            count = count + 1
        end
        assert(count == #options.labels and count > 0,
            "multilabel_confusion_matrix labels must be a non-empty dense array")
        for index = 1, count do
            local label = common.positive_integer(options.labels[index],
                "multilabel_confusion_matrix labels[" .. index .. "]")
            assert(label <= num_labels,
                "multilabel_confusion_matrix labels must be within the label range")
            assert(mapping[label] == nil, "multilabel_confusion_matrix labels must be unique")
            selected[index], mapping[label] = label, index
        end
    else
        for label = 1, num_labels do
            selected[label], mapping[label] = label, label
        end
    end
    return num_labels, threshold, options.from_logits, ignore, samplewise, selected, mapping
end

function confusion_methods:update(predictions, targets, options)
    capture.require_eager("updating a metric")
    replay.reject("updating a metric")
    assert(options == nil or type(options) == "table", "expected metric update options table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "mask" or name == "sample_weight", "unknown metric update option: " .. tostring(name))
    end
    local target_state = tensor.state(targets)
    assert(target_state and (dtype.is_integer(target_state.buffer.dtype) or target_state.buffer.dtype == "bool"),
        "multilabel metric expects integer or bool indicator targets")
    local device = common.validate_metric_device(target_state.buffer.device)
    local prediction_state = tensor.state(predictions)
    assert(prediction_state, "multilabel metric expects predictions matching the target shape")
    assert(prediction_state.buffer.device == device, "metric tensors must share a device")
    assert(layout.same_shape(prediction_state.shape, target_state.shape),
        "multilabel predictions must match the target shape")
    local rank = #target_state.shape
    assert(rank >= 2, "multilabel targets must have a sample prefix and a trailing label axis")
    local num_labels = self._num_labels
    assert(target_state.shape[rank] == num_labels, "multilabel target label axis must equal num_labels")
    local prediction_dtype = prediction_state.buffer.dtype
    local floating = dtype.is_floating(prediction_dtype)
    assert(floating or dtype.is_integer(prediction_dtype) or prediction_dtype == "bool",
        "multilabel predictions must be floating-point scores or integer/bool indicators")
    if not floating and self._from_logits ~= nil then
        error("multilabel from_logits requires floating-point predictions", 2)
    end
    local prefix_shape = {}
    for dimension = 1, rank - 1 do prefix_shape[dimension] = target_state.shape[dimension] end
    local prefix_count = 1
    for _, extent in ipairs(prefix_shape) do prefix_count = prefix_count * extent end
    local mask = common.mask_flags(options.mask, target_state, device)
    local weights = prefix_weights(options.sample_weight, target_state, prefix_shape, prefix_count, device)
    local target_boolean = target_state.buffer.dtype == "bool"
    local prediction_boolean = prediction_dtype == "bool"
    local target_raw = targets:to_table({ flat = true })
    local prediction_raw = predictions:to_table({ flat = true })
    local active = {}
    for index = 1, target_state.count do
        local sample = math.floor((index - 1) / num_labels) + 1
        local weight = weights and weights[sample] or 1
        if weight > 0 and (mask == nil or mask[index]) then
            local target = raw_indicator(target_raw[index], target_boolean)
            if self._ignore == nil or target ~= self._ignore then
                assert(target == 0 or target == 1, "multilabel targets must contain only 0 and 1")
                active[#active + 1] = {
                    index = index, sample = sample, target = target,
                    raw = prediction_raw[index], boolean = prediction_boolean,
                }
            end
        end
    end
    local use_logits = false
    if floating then
        if self._from_logits ~= nil then use_logits = self._from_logits
        else
            for _, item in ipairs(active) do
                local value = tonumber(item.raw)
                assert(value == value and math.abs(value) < math.huge,
                    "multilabel prediction scores must be finite")
                if value < 0 or value > 1 then use_logits = true end
            end
        end
        for _, item in ipairs(active) do
            local value = tonumber(item.raw)
            assert(value == value and math.abs(value) < math.huge,
                "multilabel prediction scores must be finite")
            if not use_logits then
                assert(value >= 0 and value <= 1,
                    "multilabel probabilities must be in [0, 1] when from_logits=false")
                item.predicted = value > self._threshold
            else
                item.predicted = sigmoid(value) > self._threshold
            end
        end
    else
        for _, item in ipairs(active) do
            local value = raw_indicator(item.raw, item.boolean)
            assert(value == 0 or value == 1,
                "multilabel indicator predictions must contain only 0 and 1")
            item.predicted = value == 1
        end
    end
    local base = self._samplewise and #self._samples or 0
    if self._samplewise then
        for sample = 1, prefix_count do
            self._samples[base + sample] = { tn = 0, fp = 0, fn = 0, tp = 0 }
        end
    end
    local increments = {}
    for _, item in ipairs(active) do
        local label = ((item.index - 1) % num_labels) + 1
        local slot = self._mapping[label]
        if slot then
            local weight = weights and weights[item.sample] or 1
            local key
            if self._samplewise then
                key = base + item.sample
                local counts = self._samples[key]
                local field = item.target == 1 and (item.predicted and "tp" or "fn")
                    or (item.predicted and "fp" or "tn")
                counts[field] = counts[field] + weight
            else
                local counts = increments[slot]
                if not counts then
                    counts = { tn = 0, fp = 0, fn = 0, tp = 0 }
                    increments[slot] = counts
                end
                local field = item.target == 1 and (item.predicted and "tp" or "fn")
                    or (item.predicted and "fp" or "tn")
                counts[field] = counts[field] + weight
            end
        end
    end
    if not self._samplewise then
        for slot, counts in pairs(increments) do
            local target = self._counts[slot]
            for _, field in ipairs({ "tn", "fp", "fn", "tp" }) do
                local total = target[field] + counts[field]
                assert(total == total and math.abs(total) < math.huge,
                    "multilabel_confusion_matrix count must remain finite")
                target[field] = total
            end
        end
    end
    return self
end

function confusion_methods:compute()
    capture.require_eager("computing a metric")
    replay.reject("computing a metric")
    local result = {}
    if self._samplewise then
        for index, counts in ipairs(self._samples) do
            result[index] = { { counts.tn, counts.fp }, { counts.fn, counts.tp } }
        end
    else
        for index, counts in ipairs(self._counts) do
            result[index] = { { counts.tn, counts.fp }, { counts.fn, counts.tp } }
        end
    end
    return result
end

function confusion_methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    if self._samplewise then
        self._samples = {}
    else
        for index = 1, #self._counts do
            self._counts[index] = { tn = 0, fp = 0, fn = 0, tp = 0 }
        end
    end
    return self
end

function multilabel.multilabel_confusion_matrix(options)
    local labels, threshold, from_logits, ignore, samplewise, selected, mapping = confusion_option(options)
    local counts = {}
    if not samplewise then
        for index = 1, #selected do counts[index] = { tn = 0, fp = 0, fn = 0, tp = 0 } end
    end
    return setmetatable({ _num_labels = labels, _threshold = threshold, _from_logits = from_logits,
        _ignore = ignore, _samplewise = samplewise, _selected = selected, _mapping = mapping,
        _counts = counts, _samples = {} }, { __index = confusion_methods })
end

return multilabel
