-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local common = require("snowmoon.metrics.common")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local standard = {}
local methods = {}

local function new_standard(options, mode, fields)
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    for name in pairs(options) do
        assert(fields[name], "unknown metric option: " .. tostring(name))
    end
    local classes
    if options.num_classes ~= nil then
        classes = common.positive_integer(options.num_classes, "num_classes")
        if mode == "calibration" then
            assert(classes >= 2, "calibration_error num_classes must be at least 2")
        end
    end
    local axis = options.axis
    if axis ~= nil then axis = common.positive_integer(axis, "axis") end
    local ignore = options.ignore_index
    if ignore ~= nil then ignore = common.integer(ignore, "ignore_index") end
    local metric = { _mode = mode, _configured_classes = classes, _axis = axis, _ignore = ignore }
    if mode == "balanced_accuracy" then
        local adjusted = options.adjusted
        if adjusted == nil then adjusted = false end
        assert(type(adjusted) == "boolean", "balanced_accuracy adjusted must be a boolean")
        metric._adjusted = adjusted
        metric._truth = {}
        metric._correct = {}
    elseif mode == "mcc" then
        metric._truth = {}
        metric._predicted = {}
        metric._matched = {}
        metric._total = 0
    elseif mode == "calibration" then
        local bins = options.n_bins
        if bins == nil then bins = 15 end
        bins = common.positive_integer(bins, "n_bins")
        local norm = options.norm
        if norm == nil then norm = "l1" end
        assert(norm == "l1" or norm == "l2" or norm == "max",
            "calibration_error norm must be l1, l2, or max")
        local from_logits = options.from_logits
        assert(from_logits == nil or type(from_logits) == "boolean",
            "calibration_error from_logits must be a nil or boolean")
        local positive_label
        if options.positive_label ~= nil then
            positive_label = common.positive_integer(options.positive_label, "positive_label")
            assert(positive_label == 1 or positive_label == 2,
                "calibration_error positive_label must be 1 or 2 for binary calibration")
            if classes ~= nil then
                assert(classes == 2, "calibration_error positive_label requires num_classes = 2")
            end
        end
        metric._bins = bins
        metric._norm = norm
        metric._from_logits = from_logits
        metric._positive_label = positive_label or 2
        metric._positive_configured = positive_label ~= nil
        metric._counts = {}
        metric._confidence_sums = {}
        metric._accuracy_sums = {}
        metric._total = 0
        for index = 1, bins do
            metric._counts[index], metric._confidence_sums[index], metric._accuracy_sums[index] = 0, 0, 0
        end
    elseif mode == "calibration_curve" then
        local bins = options.n_bins
        if bins == nil then bins = 5 end
        bins = common.positive_integer(bins, "n_bins")
        local strategy = options.strategy
        if strategy == nil then strategy = "uniform" end
        assert(strategy == "uniform" or strategy == "quantile",
            "calibration_curve strategy must be uniform or quantile")
        local from_logits = options.from_logits
        assert(from_logits == nil or type(from_logits) == "boolean",
            "calibration_curve from_logits must be a nil or boolean")
        local positive_label
        if options.positive_label ~= nil then
            positive_label = common.positive_integer(options.positive_label, "positive_label")
            assert(positive_label == 1 or positive_label == 2,
                "calibration_curve positive_label must be 1 or 2 for binary calibration")
            if classes ~= nil then
                assert(classes == 2, "calibration_curve positive_label requires num_classes = 2")
            end
        end
        metric._bins = bins
        metric._strategy = strategy
        metric._from_logits = from_logits
        metric._positive_label = positive_label or 2
        metric._positive_configured = positive_label ~= nil
        metric._probabilities = {}
        metric._positives = {}
        metric._weights = {}
    elseif mode == "classwise_calibration" then
        assert(classes ~= nil, "num_classes is required")
        assert(classes >= 2, "classwise_calibration_error num_classes must be at least 2")
        local bins = options.n_bins
        if bins == nil then bins = 15 end
        bins = common.positive_integer(bins, "n_bins")
        local norm = options.norm
        if norm == nil then norm = "l1" end
        assert(norm == "l1" or norm == "l2" or norm == "max",
            "classwise_calibration_error norm must be l1, l2, or max")
        local from_logits = options.from_logits
        assert(from_logits == nil or type(from_logits) == "boolean",
            "classwise_calibration_error from_logits must be a nil or boolean")
        local average = options.average
        if average == nil then average = "macro" end
        assert(average == "macro" or average == "none",
            "classwise_calibration_error average must be macro or none")
        metric._bins = bins
        metric._norm = norm
        metric._from_logits = from_logits
        metric._average = average
        metric._counts, metric._confidence_sums, metric._accuracy_sums = {}, {}, {}
        metric._total = 0
        for class = 1, classes do
            metric._counts[class], metric._confidence_sums[class], metric._accuracy_sums[class] = {}, {}, {}
            for bin = 1, bins do
                metric._counts[class][bin] = 0
                metric._confidence_sums[class][bin] = 0
                metric._accuracy_sums[class][bin] = 0
            end
        end
    end
    return setmetatable(metric, { __index = methods })
end

local function validate_update(options)
    capture.require_eager("updating a metric")
    replay.reject("updating a metric")
    assert(options == nil or type(options) == "table", "expected metric update options table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "mask" or name == "sample_weight" or name == "weight",
            "unknown metric update option: " .. tostring(name))
    end
    -- `weight` is intentionally rejected in favor of the canonical `sample_weight` option.
    assert(options.weight == nil, "weighted metric updates are not supported by standard metrics; use sample_weight")
    return options
end

local function prediction_ids(metric, predictions, target_state, labels, active, name)
    local input_state = tensor.state(predictions)
    assert(input_state ~= nil, name .. " expects predictions and integer targets")
    assert(input_state.buffer.device == target_state.buffer.device, "metric tensors must share a device")
    local predicted, classes
    if dtype.is_integer(input_state.buffer.dtype) then
        assert(metric._configured_classes ~= nil, "num_classes is required for integer predictions")
        assert(layout.same_shape(input_state.shape, target_state.shape), "prediction IDs must match the target shape")
        predicted = predictions:to_table({ flat = true })
        classes = metric._configured_classes
    else
        assert(dtype.is_floating(input_state.buffer.dtype), "predictions must be logits or integer IDs")
        local rank = #input_state.shape
        assert(rank == #target_state.shape + 1, "logits must have one additional class axis")
        local axis = layout.index(metric._axis or rank, rank, "metric class axis")
        local outer = {}
        for dimension = 1, rank do
            if dimension ~= axis then outer[#outer + 1] = input_state.shape[dimension] end
        end
        assert(layout.same_shape(outer, target_state.shape),
            "target shape must match logits without the class axis")
        classes = input_state.shape[axis]
        assert(metric._configured_classes == nil or metric._configured_classes == classes,
            "logits class count does not match num_classes")
        local best_index = predictions:argmax(axis, false)
        predicted = best_index:to_table({ flat = true })
    end
    return predicted, classes
end

local function update_balanced(metric, predictions, targets, options)
    options = validate_update(options)
    local target_state = tensor.state(targets)
    assert(target_state and dtype.is_integer(target_state.buffer.dtype),
        "metric expects predictions and integer targets")
    local device = common.validate_metric_device(target_state.buffer.device)
    local labels = common.target_labels(targets, device)
    local mask = common.mask_flags(options.mask, target_state, device)
    local weights = common.sample_weights(options.sample_weight, target_state, device)
    local active = common.active_indices(labels, mask, metric._ignore)
    local predicted, classes = prediction_ids(metric, predictions, target_state, labels, active, "balanced_accuracy")
    metric._classes = classes
    local truth_inc, correct_inc = {}, {}
    for _, index in ipairs(active) do
        local weight = weights and weights[index] or 1
        if weight > 0 then
            local label = labels[index]
            local predicted_id = tonumber(predicted[index])
            assert(label >= 1 and label <= classes and predicted_id >= 1 and predicted_id <= classes
                and predicted_id % 1 == 0, "metric target or predicted ID is outside the class range")
            truth_inc[label] = (truth_inc[label] or 0) + weight
            if predicted_id == label then correct_inc[label] = (correct_inc[label] or 0) + weight end
        end
    end
    for class = 1, classes do
        local truth = (metric._truth[class] or 0) + (truth_inc[class] or 0)
        local correct = (metric._correct[class] or 0) + (correct_inc[class] or 0)
        if weights == nil then
            assert(truth < 2^53, "metric count exceeds Lua's exact integer range")
        else
            assert(truth < math.huge, "metric weight exceeds numeric range")
        end
        metric._truth[class], metric._correct[class] = truth, correct
    end
    return metric
end

function methods:_update_balanced(predictions, targets, options)
    return update_balanced(self, predictions, targets, options)
end

local function update_mcc(metric, predictions, targets, options)
    options = validate_update(options)
    local target_state = tensor.state(targets)
    assert(target_state and dtype.is_integer(target_state.buffer.dtype),
        "metric expects predictions and integer targets")
    local device = common.validate_metric_device(target_state.buffer.device)
    local labels = common.target_labels(targets, device)
    local mask = common.mask_flags(options.mask, target_state, device)
    local weights = common.sample_weights(options.sample_weight, target_state, device)
    local active = common.active_indices(labels, mask, metric._ignore)
    local predicted, classes = prediction_ids(metric, predictions, target_state, labels, active, "matthews_corrcoef")
    metric._classes = classes
    local truth_inc, predicted_inc, matched_inc, total_inc = {}, {}, {}, 0
    for _, index in ipairs(active) do
        local weight = weights and weights[index] or 1
        if weight > 0 then
            local label = labels[index]
            local predicted_id = tonumber(predicted[index])
            assert(label >= 1 and label <= classes and predicted_id >= 1 and predicted_id <= classes
                and predicted_id % 1 == 0, "metric target or predicted ID is outside the class range")
            truth_inc[label] = (truth_inc[label] or 0) + weight
            predicted_inc[predicted_id] = (predicted_inc[predicted_id] or 0) + weight
            if predicted_id == label then matched_inc[label] = (matched_inc[label] or 0) + weight end
            total_inc = total_inc + weight
        end
    end
    local total = metric._total + total_inc
    if weights == nil then
        assert(total < 2^53, "metric count exceeds Lua's exact integer range")
    else
        assert(total < math.huge, "metric weight exceeds numeric range")
    end
    for class = 1, classes do
        metric._truth[class] = (metric._truth[class] or 0) + (truth_inc[class] or 0)
        metric._predicted[class] = (metric._predicted[class] or 0) + (predicted_inc[class] or 0)
        metric._matched[class] = (metric._matched[class] or 0) + (matched_inc[class] or 0)
    end
    metric._total = total
    return metric
end

function methods:_update_mcc(predictions, targets, options)
    return update_mcc(self, predictions, targets, options)
end

local function sigmoid(value)
    if value >= 0 then
        local exp = math.exp(-value)
        return 1 / (1 + exp)
    end
    local exp = math.exp(value)
    return exp / (1 + exp)
end

local function softmax_row(row, offset, classes)
    local maximum = -math.huge
    for class = 1, classes do
        local value = row[offset + class]
        assert(value == value and math.abs(value) < math.huge,
            "calibration_error predictions must be finite")
        if value > maximum then maximum = value end
    end
    local total = 0
    local probabilities = {}
    for class = 1, classes do
        probabilities[class] = math.exp(row[offset + class] - maximum)
        total = total + probabilities[class]
    end
    for class = 1, classes do probabilities[class] = probabilities[class] / total end
    return probabilities
end

local function update_calibration(metric, predictions, targets, options)
    options = validate_update(options)
    local target_state = tensor.state(targets)
    assert(target_state and dtype.is_integer(target_state.buffer.dtype),
        "calibration_error expects predictions and integer targets")
    local device = common.validate_metric_device(target_state.buffer.device)
    local input_state = tensor.state(predictions)
    assert(input_state ~= nil and dtype.is_floating(input_state.buffer.dtype),
        "calibration_error expects floating-point prediction scores")
    assert(input_state.buffer.device == device, "metric tensors must share a device")
    local labels = common.target_labels(targets, device)
    local mask = common.mask_flags(options.mask, target_state, device)
    local weights = common.sample_weights(options.sample_weight, target_state, device)
    local active = common.active_indices(labels, mask, metric._ignore)

    local input_rank, target_rank = #input_state.shape, #target_state.shape
    local binary = input_rank == target_rank
    if not binary then
        assert(input_rank == target_rank + 1,
            "calibration_error predictions must match targets for binary scores or add one class axis")
        assert(not metric._positive_configured,
            "calibration_error positive_label applies only to binary calibration")
        assert(metric._configured_classes ~= nil,
            "calibration_error num_classes is required for class-axis predictions")
    else
        if metric._configured_classes ~= nil then
            assert(metric._configured_classes == 2,
                "binary calibration_error requires num_classes = 2 or nil")
        end
    end

    local samples = {}
    if binary then
        assert(layout.same_shape(input_state.shape, target_state.shape),
            "binary calibration scores must match the target shape")
        local raw = predictions:to_table({ flat = true })
        local use_logits = metric._from_logits
        if use_logits == nil then
            use_logits = false
            for _, index in ipairs(active) do
                if weights == nil or weights[index] > 0 then
                    local value = tonumber(raw[index])
                    assert(value == value and math.abs(value) < math.huge,
                        "calibration_error predictions must be finite")
                    if value < 0 or value > 1 then use_logits = true end
                end
            end
        end
        for _, index in ipairs(active) do
            local weight = weights and weights[index] or 1
            if weight > 0 then
                local value = tonumber(raw[index])
                assert(value == value and math.abs(value) < math.huge,
                    "calibration_error predictions must be finite")
                local probability = use_logits and sigmoid(value) or value
                if not use_logits then
                    assert(probability >= 0 and probability <= 1,
                        "calibration_error probabilities must be in [0, 1] when from_logits=false")
                end
                local label = labels[index]
                assert(label >= 1 and label <= 2,
                    "binary calibration_error targets must be class IDs 1 or 2")
                samples[#samples + 1] = { probability, label == metric._positive_label and 1 or 0, weight }
            end
        end
    else
        local classes = metric._configured_classes
        local axis = layout.index(metric._axis or input_rank, input_rank, "metric class axis")
        local outer = {}
        for dimension = 1, input_rank do
            if dimension ~= axis then outer[#outer + 1] = input_state.shape[dimension] end
        end
        assert(layout.same_shape(outer, target_state.shape),
            "target shape must match calibration scores without the class axis")
        assert(input_state.shape[axis] == classes, "calibration prediction class count does not match num_classes")
        local permutation = {}
        for dimension = 1, input_rank do
            if dimension ~= axis then permutation[#permutation + 1] = dimension end
        end
        permutation[#permutation + 1] = axis
        local raw = predictions:permute(permutation):contiguous():to_table({ flat = true })
        local use_logits = metric._from_logits
        if use_logits == nil then
            use_logits = false
            for _, index in ipairs(active) do
                if weights == nil or weights[index] > 0 then
                    local offset = (index - 1) * classes
                    for class = 1, classes do
                        local value = tonumber(raw[offset + class])
                        assert(value == value and math.abs(value) < math.huge,
                            "calibration_error predictions must be finite")
                        if value < 0 or value > 1 then use_logits = true end
                    end
                end
            end
        else
            for _, index in ipairs(active) do
                if weights == nil or weights[index] > 0 then
                    local offset = (index - 1) * classes
                    for class = 1, classes do
                        local value = tonumber(raw[offset + class])
                        assert(value == value and math.abs(value) < math.huge,
                            "calibration_error predictions must be finite")
                    end
                end
            end
        end
        for _, index in ipairs(active) do
            local weight = weights and weights[index] or 1
            if weight > 0 then
                local offset = (index - 1) * classes
                local probabilities
                if use_logits then
                    probabilities = softmax_row(raw, offset, classes)
                else
                    probabilities = {}
                    for class = 1, classes do
                        local value = tonumber(raw[offset + class])
                        assert(value >= 0 and value <= 1,
                            "calibration_error probabilities must be in [0, 1] when from_logits=false")
                        probabilities[class] = value
                    end
                end
                local best_class, best_probability = 1, probabilities[1]
                for class = 2, classes do
                    if probabilities[class] > best_probability then
                        best_probability, best_class = probabilities[class], class
                    end
                end
                local label = labels[index]
                assert(label >= 1 and label <= classes,
                    "calibration_error target class ID is outside the class range")
                samples[#samples + 1] = { best_probability, best_class == label and 1 or 0, weight }
            end
        end
    end

    local counts, confidence_sums, accuracy_sums = {}, {}, {}
    for index = 1, metric._bins do
        counts[index] = metric._counts[index]
        confidence_sums[index] = metric._confidence_sums[index]
        accuracy_sums[index] = metric._accuracy_sums[index]
    end
    local total = metric._total
    for _, sample in ipairs(samples) do total = total + sample[3] end
    if weights == nil then
        assert(total < 2^53, "metric count exceeds Lua's exact integer range")
    else
        assert(total < math.huge, "metric weight exceeds numeric range")
    end
    for _, sample in ipairs(samples) do
        local confidence, accuracy, weight = sample[1], sample[2], sample[3]
        assert(confidence == confidence and confidence >= 0 and confidence <= 1,
            "calibration_error confidence must be in [0, 1]")
        local bin_index = math.floor(confidence * metric._bins) + 1
        if bin_index > metric._bins then bin_index = metric._bins end
        if bin_index < 1 then bin_index = 1 end
        counts[bin_index] = counts[bin_index] + weight
        confidence_sums[bin_index] = confidence_sums[bin_index] + weight * confidence
        accuracy_sums[bin_index] = accuracy_sums[bin_index] + weight * accuracy
    end
    metric._counts, metric._confidence_sums, metric._accuracy_sums = counts, confidence_sums, accuracy_sums
    metric._total = total
    return metric
end

function methods:_update_calibration(predictions, targets, options)
    return update_calibration(self, predictions, targets, options)
end

local function update_calibration_curve(metric, predictions, targets, options)
    options = validate_update(options)
    local target_state = tensor.state(targets)
    assert(target_state and dtype.is_integer(target_state.buffer.dtype),
        "calibration_curve expects predictions and integer targets")
    local device = common.validate_metric_device(target_state.buffer.device)
    local input_state = tensor.state(predictions)
    assert(input_state ~= nil and dtype.is_floating(input_state.buffer.dtype),
        "calibration_curve expects floating-point prediction scores")
    assert(input_state.buffer.device == device, "metric tensors must share a device")
    assert(layout.same_shape(input_state.shape, target_state.shape),
        "calibration_curve scores must match the target shape")
    if metric._configured_classes ~= nil then
        assert(metric._configured_classes == 2,
            "calibration_curve requires num_classes = 2 or nil")
    end
    local labels = common.target_labels(targets, device)
    local mask = common.mask_flags(options.mask, target_state, device)
    local weights = common.sample_weights(options.sample_weight, target_state, device)
    local active = common.active_indices(labels, mask, metric._ignore)
    local raw = predictions:to_table({ flat = true })
    local use_logits = metric._from_logits
    if use_logits == nil then
        use_logits = false
        for _, index in ipairs(active) do
            if weights == nil or weights[index] > 0 then
                local value = tonumber(raw[index])
                assert(value == value and math.abs(value) < math.huge,
                    "calibration_curve predictions must be finite")
                if value < 0 or value > 1 then use_logits = true end
            end
        end
    end
    local probabilities, positives, sample_weights = {}, {}, {}
    for _, index in ipairs(active) do
        local weight = weights and weights[index] or 1
        if weight > 0 then
            local value = tonumber(raw[index])
            assert(value == value and math.abs(value) < math.huge,
                "calibration_curve predictions must be finite")
            local probability = use_logits and sigmoid(value) or value
            if not use_logits then
                assert(probability >= 0 and probability <= 1,
                    "calibration_curve probabilities must be in [0, 1] when from_logits=false")
            end
            local label = labels[index]
            assert(label >= 1 and label <= 2,
                "calibration_curve targets must be class IDs 1 or 2")
            probabilities[#probabilities + 1] = probability
            positives[#positives + 1] = label == metric._positive_label and 1 or 0
            sample_weights[#sample_weights + 1] = weight
        end
    end
    for _, probability in ipairs(probabilities) do
        metric._probabilities[#metric._probabilities + 1] = probability
    end
    for _, positive in ipairs(positives) do
        metric._positives[#metric._positives + 1] = positive
    end
    for _, weight in ipairs(sample_weights) do
        metric._weights[#metric._weights + 1] = weight
    end
    return metric
end

local function update_classwise_calibration(metric, predictions, targets, options)
    options = validate_update(options)
    local target_state = tensor.state(targets)
    assert(target_state and dtype.is_integer(target_state.buffer.dtype),
        "classwise_calibration_error expects predictions and integer targets")
    local device = common.validate_metric_device(target_state.buffer.device)
    local input_state = tensor.state(predictions)
    assert(input_state ~= nil and dtype.is_floating(input_state.buffer.dtype),
        "classwise_calibration_error expects floating-point prediction scores")
    assert(input_state.buffer.device == device, "metric tensors must share a device")
    local labels = common.target_labels(targets, device)
    local mask = common.mask_flags(options.mask, target_state, device)
    local weights = common.sample_weights(options.sample_weight, target_state, device)
    local active = common.active_indices(labels, mask, metric._ignore)
    local classes = metric._configured_classes
    local input_rank = #input_state.shape
    assert(input_rank == #target_state.shape + 1,
        "classwise_calibration_error predictions must add one class axis")
    local axis = layout.index(metric._axis or input_rank, input_rank, "metric class axis")
    local outer = {}
    for dimension = 1, input_rank do
        if dimension ~= axis then outer[#outer + 1] = input_state.shape[dimension] end
    end
    assert(layout.same_shape(outer, target_state.shape),
        "target shape must match predictions without the class axis")
    assert(input_state.shape[axis] == classes,
        "calibration prediction class count does not match num_classes")
    local permutation = {}
    for dimension = 1, input_rank do
        if dimension ~= axis then permutation[#permutation + 1] = dimension end
    end
    permutation[#permutation + 1] = axis
    local raw = predictions:permute(permutation):contiguous():to_table({ flat = true })
    local use_logits = metric._from_logits
    if use_logits == nil then
        use_logits = false
        for _, index in ipairs(active) do
            if weights == nil or weights[index] > 0 then
                local offset = (index - 1) * classes
                for class = 1, classes do
                    local value = tonumber(raw[offset + class])
                    assert(value == value and math.abs(value) < math.huge,
                        "classwise_calibration_error predictions must be finite")
                    if value < 0 or value > 1 then use_logits = true end
                end
            end
        end
    else
        for _, index in ipairs(active) do
            if weights == nil or weights[index] > 0 then
                local offset = (index - 1) * classes
                for class = 1, classes do
                    local value = tonumber(raw[offset + class])
                    assert(value == value and math.abs(value) < math.huge,
                        "classwise_calibration_error predictions must be finite")
                end
            end
        end
    end
    local increment_counts, increment_conf, increment_acc = {}, {}, {}
    for class = 1, classes do
        increment_counts[class], increment_conf[class], increment_acc[class] = {}, {}, {}
        for bin = 1, metric._bins do
            increment_counts[class][bin], increment_conf[class][bin], increment_acc[class][bin] = 0, 0, 0
        end
    end
    local total_increment = 0
    for _, index in ipairs(active) do
        local weight = weights and weights[index] or 1
        if weight > 0 then
            local label = labels[index]
            assert(label >= 1 and label <= classes,
                "classwise_calibration_error target class ID is outside the class range")
            local offset = (index - 1) * classes
            local probabilities
            if use_logits then
                probabilities = softmax_row(raw, offset, classes)
            else
                probabilities = {}
                for class = 1, classes do
                    local value = tonumber(raw[offset + class])
                    assert(value >= 0 and value <= 1,
                        "classwise_calibration_error probabilities must be in [0, 1] when from_logits=false")
                    probabilities[class] = value
                end
            end
            for class = 1, classes do
                local probability = probabilities[class]
                local bin = math.floor(probability * metric._bins) + 1
                if bin > metric._bins then bin = metric._bins end
                if bin < 1 then bin = 1 end
                increment_counts[class][bin] = increment_counts[class][bin] + weight
                increment_conf[class][bin] = increment_conf[class][bin] + weight * probability
                if label == class then increment_acc[class][bin] = increment_acc[class][bin] + weight end
            end
            total_increment = total_increment + weight
        end
    end
    local total = metric._total + total_increment
    if weights == nil then
        assert(total < 2^53, "metric count exceeds Lua's exact integer range")
    else
        assert(total < math.huge, "metric weight exceeds numeric range")
    end
    for class = 1, classes do
        for bin = 1, metric._bins do
            metric._counts[class][bin] = metric._counts[class][bin] + increment_counts[class][bin]
            metric._confidence_sums[class][bin] = metric._confidence_sums[class][bin] + increment_conf[class][bin]
            metric._accuracy_sums[class][bin] = metric._accuracy_sums[class][bin] + increment_acc[class][bin]
        end
    end
    metric._total = total
    return metric
end

function methods:update(predictions, targets, options)
    if self._mode == "balanced_accuracy" then return update_balanced(self, predictions, targets, options) end
    if self._mode == "mcc" then return update_mcc(self, predictions, targets, options) end
    if self._mode == "calibration" then return update_calibration(self, predictions, targets, options) end
    if self._mode == "calibration_curve" then return update_calibration_curve(self, predictions, targets, options) end
    return update_classwise_calibration(self, predictions, targets, options)
end

local function compute_balanced(metric)
    local classes = metric._configured_classes
    if metric._classes ~= nil then classes = metric._classes end
    if classes == nil then return 0 end
    local present, sum = 0, 0
    for class = 1, classes do
        local truth = metric._truth[class] or 0
        if truth > 0 then
            present = present + 1
            sum = sum + (metric._correct[class] or 0) / truth
        end
    end
    if present == 0 then return 0 end
    local score = sum / present
    if metric._adjusted then
        if present <= 1 then return 0 end
        local chance = 1 / present
        score = (score - chance) / (1 - chance)
    end
    return score
end

local function compute_mcc(metric)
    local classes = metric._configured_classes
    if metric._classes ~= nil then classes = metric._classes end
    if classes == nil or metric._total == 0 then return 0 end
    local total = metric._total
    local diagonal, truth_dot_predicted, predicted_sq, truth_sq = 0, 0, 0, 0
    for class = 1, classes do
        local truth = metric._truth[class] or 0
        local predicted = metric._predicted[class] or 0
        diagonal = diagonal + (metric._matched[class] or 0)
        truth_dot_predicted = truth_dot_predicted + truth * predicted
        predicted_sq = predicted_sq + predicted * predicted
        truth_sq = truth_sq + truth * truth
    end
    local cov_ytyp = diagonal * total - truth_dot_predicted
    local cov_ypyp = total * total - predicted_sq
    local cov_ytyt = total * total - truth_sq
    if cov_ypyp == 0 or cov_ytyt == 0 then return 0 end
    return cov_ytyp / math.sqrt(cov_ypyp * cov_ytyt)
end

local function compute_calibration(metric)
    local total = metric._total
    if total == 0 then return 0 end
    local l1, l2_sq, worst = 0, 0, 0
    for index = 1, metric._bins do
        local count = metric._counts[index]
        if count > 0 then
            local confidence = metric._confidence_sums[index] / count
            local accuracy = metric._accuracy_sums[index] / count
            local difference = math.abs(accuracy - confidence)
            local proportion = count / total
            l1 = l1 + proportion * difference
            l2_sq = l2_sq + proportion * difference * difference
            if difference > worst then worst = difference end
        end
    end
    if metric._norm == "l1" then return l1 end
    if metric._norm == "max" then return worst end
    return math.sqrt(l2_sq)
end

local function quantile(sorted, length, probability)
    if length == 1 then return sorted[1] end
    local position = probability * (length - 1)
    local lower = math.floor(position) + 1
    local fraction = position - (lower - 1)
    if lower >= length then return sorted[length] end
    return sorted[lower] + fraction * (sorted[lower + 1] - sorted[lower])
end

local function compute_calibration_curve(metric)
    local probabilities = metric._probabilities
    local positives = metric._positives
    local sample_weights = metric._weights
    local count = #probabilities
    if count == 0 then return { prob_true = {}, prob_pred = {} } end
    local bins = metric._bins
    local edges = {}
    if metric._strategy == "uniform" then
        for index = 1, bins + 1 do edges[index] = (index - 1) / bins end
    else
        local sorted = {}
        for index = 1, count do sorted[index] = probabilities[index] end
        table.sort(sorted)
        for index = 1, bins + 1 do
            edges[index] = quantile(sorted, count, (index - 1) / bins)
        end
    end
    local totals, sums, true_sum = {}, {}, {}
    for index = 1, bins do totals[index], sums[index], true_sum[index] = 0, 0, 0 end
    for index = 1, count do
        local probability = probabilities[index]
        local bin = 1
        while bin <= bins - 1 and probability > edges[bin + 1] do bin = bin + 1 end
        local weight = sample_weights and sample_weights[index] or 1
        totals[bin] = totals[bin] + weight
        sums[bin] = sums[bin] + weight * probability
        true_sum[bin] = true_sum[bin] + weight * positives[index]
    end
    local prob_true, prob_pred = {}, {}
    for index = 1, bins do
        if totals[index] > 0 then
            prob_true[#prob_true + 1] = true_sum[index] / totals[index]
            prob_pred[#prob_pred + 1] = sums[index] / totals[index]
        end
    end
    return { prob_true = prob_true, prob_pred = prob_pred }
end

local function compute_classwise_calibration(metric)
    local classes = metric._configured_classes
    local total = metric._total
    if total == 0 then
        if metric._average == "none" then
            local zeros = {}
            for class = 1, classes do zeros[class] = 0 end
            return zeros
        end
        return 0
    end
    local values = {}
    for class = 1, classes do
        local l1, l2_sq, worst = 0, 0, 0
        for bin = 1, metric._bins do
            local count = metric._counts[class][bin]
            if count > 0 then
                local confidence = metric._confidence_sums[class][bin] / count
                local accuracy = metric._accuracy_sums[class][bin] / count
                local difference = math.abs(accuracy - confidence)
                local proportion = count / total
                l1 = l1 + proportion * difference
                l2_sq = l2_sq + proportion * difference * difference
                if difference > worst then worst = difference end
            end
        end
        if metric._norm == "l1" then values[class] = l1
        elseif metric._norm == "max" then values[class] = worst
        else values[class] = math.sqrt(l2_sq) end
    end
    if metric._average == "none" then return values end
    local sum = 0
    for class = 1, classes do sum = sum + values[class] end
    return sum / classes
end

function methods:compute()
    if self._mode == "balanced_accuracy" then return compute_balanced(self) end
    if self._mode == "mcc" then return compute_mcc(self) end
    if self._mode == "calibration" then return compute_calibration(self) end
    if self._mode == "calibration_curve" then return compute_calibration_curve(self) end
    return compute_classwise_calibration(self)
end

function methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    if self._mode == "balanced_accuracy" then
        self._truth, self._correct, self._classes = {}, {}, nil
    elseif self._mode == "mcc" then
        self._truth, self._predicted, self._matched, self._total, self._classes = {}, {}, {}, 0, nil
    elseif self._mode == "calibration" then
        self._counts, self._confidence_sums, self._accuracy_sums, self._total = {}, {}, {}, 0
        for index = 1, self._bins do
            self._counts[index], self._confidence_sums[index], self._accuracy_sums[index] = 0, 0, 0
        end
    elseif self._mode == "calibration_curve" then
        self._probabilities, self._positives, self._weights = {}, {}, {}
    else
        self._total = 0
        for class = 1, self._configured_classes do
            for bin = 1, self._bins do
                self._counts[class][bin] = 0
                self._confidence_sums[class][bin] = 0
                self._accuracy_sums[class][bin] = 0
            end
        end
    end
    return self
end

function standard.balanced_accuracy(options)
    return new_standard(options, "balanced_accuracy",
        { num_classes = true, axis = true, ignore_index = true, adjusted = true })
end

function standard.mcc(options)
    return new_standard(options, "mcc",
        { num_classes = true, axis = true, ignore_index = true })
end

standard.matthews_corrcoef = standard.mcc

function standard.calibration_error(options)
    return new_standard(options, "calibration",
        { num_classes = true, axis = true, ignore_index = true, n_bins = true, norm = true,
          from_logits = true, positive_label = true })
end

function standard.calibration_curve(options)
    return new_standard(options, "calibration_curve",
        { num_classes = true, ignore_index = true, n_bins = true, strategy = true,
          from_logits = true, positive_label = true })
end

function standard.classwise_calibration_error(options)
    return new_standard(options, "classwise_calibration",
        { num_classes = true, axis = true, ignore_index = true, n_bins = true, norm = true,
          from_logits = true, average = true })
end

return standard
