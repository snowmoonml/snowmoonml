-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local common = require("snowmoon.metrics.common")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local ranking = {}
local methods = {}

local option_fields = {
    num_classes = true, average = true, positive_label = true,
    axis = true, ignore_index = true, from_logits = true, max_fpr = true,
    drop_intermediate = true, multi_class = true, thresholds = true,
}
local averages = { macro = true, weighted = true, none = true, micro = true }

local function new(options, mode)
    assert(mode == "roc_auc" or mode == "average_precision"
        or mode == "roc_curve" or mode == "precision_recall_curve", "unknown ranking metric mode")
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    for name in pairs(options) do
        assert(option_fields[name], "unknown metric option: " .. tostring(name))
    end
    local classes
    if options.num_classes ~= nil then
        classes = common.positive_integer(options.num_classes, "num_classes")
        assert(classes >= 2, "num_classes must be at least 2 for ranking metrics")
    end
    local curve_mode = mode == "roc_curve" or mode == "precision_recall_curve"
    if curve_mode then
        assert(options.average == nil, "average is not supported by curve metrics")
        assert(options.multi_class == nil, "multi_class is not supported by curve metrics")
    elseif options.drop_intermediate ~= nil then
        error("drop_intermediate is only supported by curve metrics", 2)
    end
    local average = options.average == nil and "macro" or options.average
    assert(type(average) == "string" and averages[average],
        "ranking metric average must be macro, weighted, micro, or none")
    local multi_class = options.multi_class
    if multi_class == nil then multi_class = "ovr" end
    assert(type(multi_class) == "string" and (multi_class == "ovr" or multi_class == "ovo"),
        "ranking multi_class must be ovr or ovo")
    if multi_class == "ovo" then
        assert(mode == "roc_auc", "multi_class = \"ovo\" is only supported by roc_auc")
        assert(average ~= "none" and average ~= "micro",
            "average must be macro or weighted when multi_class = \"ovo\"")
    end
    local positive_label = options.positive_label
    local positive_configured = positive_label ~= nil
    if positive_label == nil then positive_label = 2 end
    positive_label = common.positive_integer(positive_label, "positive_label")
    assert(positive_label == 1 or positive_label == 2,
        "positive_label must be 1 or 2 for one-based binary ranking")
    local axis = options.axis
    if axis ~= nil then axis = common.positive_integer(axis, "axis") end
    local ignore = options.ignore_index
    if ignore ~= nil then ignore = common.integer(ignore, "ignore_index") end
    local from_logits = options.from_logits
    assert(from_logits == nil or type(from_logits) == "boolean",
        "ranking from_logits must be a nil or boolean")
    local drop_intermediate = options.drop_intermediate
    if curve_mode then
        if drop_intermediate == nil then drop_intermediate = mode == "roc_curve" end
        assert(type(drop_intermediate) == "boolean", mode .. " drop_intermediate must be a boolean")
    end
    local thresholds = options.thresholds
    if thresholds ~= nil then
        assert(curve_mode, "thresholds is only supported by curve metrics")
        assert(options.drop_intermediate == nil,
            "drop_intermediate is only supported for exact curves (thresholds = nil)")
        if type(thresholds) == "number" then
            assert(thresholds == thresholds and thresholds % 1 == 0 and thresholds >= 2 and thresholds < 2^53,
                "curve thresholds integer must be an integer >= 2")
            local count = thresholds
            thresholds = {}
            for index = 1, count do thresholds[index] = (index - 1) / (count - 1) end
        elseif type(thresholds) == "table" then
            assert(#thresholds > 0, "curve thresholds list must be non-empty")
            local copy = {}
            for index = 1, #thresholds do
                local value = thresholds[index]
                assert(type(value) == "number" and value == value and math.abs(value) < math.huge
                    and value >= 0 and value <= 1, "curve thresholds must be numbers in [0, 1]")
                assert(index == 1 or value > copy[index - 1],
                    "curve thresholds must be strictly increasing")
                copy[index] = value
            end
            thresholds = copy
        else
            error("curve thresholds must be an integer >= 2 or a list of numbers in [0, 1]", 2)
        end
    end
    local max_fpr = options.max_fpr
    if max_fpr ~= nil then
        assert(mode == "roc_auc", "max_fpr is only supported by roc_auc")
        assert(type(max_fpr) == "number" and max_fpr == max_fpr and max_fpr > 0 and max_fpr <= 1,
            "ranking max_fpr must be in (0, 1]")
    end
    return setmetatable({
        _mode = mode, _configured_classes = classes, _average = average,
        _positive_label = positive_label, _positive_configured = positive_configured,
        _axis = axis, _ignore = ignore, _from_logits = from_logits, _max_fpr = max_fpr,
        _drop_intermediate = drop_intermediate, _multi_class = multi_class,
        _multi_class_configured = options.multi_class ~= nil,
        _format = nil, _classes = classes, _scores = {}, _labels = {}, _targets = {}, _weights = {},
        _thresholds = thresholds, _bin_counts = nil,
    }, { __index = methods })
end

local function sorted_pairs(scores, labels, weights)
    local pairs_list = {}
    for index = 1, #scores do
        pairs_list[index] = { score = scores[index], positive = labels[index] == 1, index = index,
            weight = weights and weights[index] or 1 }
    end
    table.sort(pairs_list, function(left, right)
        if left.score == right.score then return left.index < right.index end
        return left.score > right.score
    end)
    return pairs_list
end

local function binary_roc_auc(scores, labels, weights, max_fpr)
    local positives, negatives = 0, 0
    for index = 1, #labels do
        local weight = weights and weights[index] or 1
        if labels[index] == 1 then positives = positives + weight else negatives = negatives + weight end
    end
    if positives == 0 or negatives == 0 then return 0 end
    local ordered = sorted_pairs(scores, labels, weights)
    local true_positive, false_positive = 0, 0
    local previous_fpr, previous_tpr = 0, 0
    local area, index = 0, 1
    local partial
    while index <= #ordered do
        local score = ordered[index].score
        local group_positives, group_negatives = 0, 0
        while index <= #ordered and ordered[index].score == score do
            if ordered[index].positive then group_positives = group_positives + ordered[index].weight
            else group_negatives = group_negatives + ordered[index].weight end
            index = index + 1
        end
        true_positive = true_positive + group_positives
        false_positive = false_positive + group_negatives
        local fpr = false_positive / negatives
        local tpr = true_positive / positives
        if max_fpr ~= nil and max_fpr < 1 and partial == nil and fpr >= max_fpr then
            local fraction = fpr > previous_fpr and (max_fpr - previous_fpr) / (fpr - previous_fpr) or 0
            local interpolated_tpr = previous_tpr + fraction * (tpr - previous_tpr)
            partial = area + (max_fpr - previous_fpr) * (previous_tpr + interpolated_tpr) / 2
            break
        end
        area = area + (fpr - previous_fpr) * (tpr + previous_tpr) / 2
        previous_fpr, previous_tpr = fpr, tpr
    end
    if max_fpr == nil or max_fpr == 1 then return area end
    if partial == nil then partial = area end
    local min_area = 0.5 * max_fpr * max_fpr
    local max_area = max_fpr
    return 0.5 * (1 + (partial - min_area) / (max_area - min_area))
end

local function binary_average_precision(scores, labels, weights)
    local positives = 0
    for index = 1, #labels do
        if labels[index] == 1 then positives = positives + (weights and weights[index] or 1) end
    end
    if positives == 0 then return 0 end
    local ordered = sorted_pairs(scores, labels, weights)
    local true_positive, false_positive = 0, 0
    local average_precision, index = 0, 1
    while index <= #ordered do
        local score = ordered[index].score
        local group_positives, group_negatives = 0, 0
        while index <= #ordered and ordered[index].score == score do
            if ordered[index].positive then group_positives = group_positives + ordered[index].weight
            else group_negatives = group_negatives + ordered[index].weight end
            index = index + 1
        end
        true_positive = true_positive + group_positives
        false_positive = false_positive + group_negatives
        if group_positives > 0 then
            local precision = true_positive / (true_positive + false_positive)
            average_precision = average_precision + (group_positives / positives) * precision
        end
    end
    return average_precision
end

local function metric_for(mode)
    return mode == "roc_auc" and binary_roc_auc or binary_average_precision
end

local function init_bin_counts(classes, thresholds)
    local counts = {}
    for class = 1, classes do
        local class_counts = {}
        for index = 1, thresholds do class_counts[index] = { tp = 0, fp = 0, fn = 0, tn = 0 } end
        counts[class] = class_counts
    end
    return counts
end

local function merge_bin_counts(target, increments)
    for class = 1, #increments do
        for index = 1, #increments[class] do
            local dst, src = target[class][index], increments[class][index]
            dst.tp, dst.fp, dst.fn, dst.tn = dst.tp + src.tp, dst.fp + src.fp,
                dst.fn + src.fn, dst.tn + src.tn
        end
    end
end

local function add_bin_count(counts, class, threshold, predicted, positive, weight)
    local entry = counts[class][threshold]
    if positive then
        if predicted then entry.tp = entry.tp + weight else entry.fn = entry.fn + weight end
    elseif predicted then
        entry.fp = entry.fp + weight
    else
        entry.tn = entry.tn + weight
    end
end

function methods:update(predictions, targets, options)
    capture.require_eager("updating a metric")
    replay.reject("updating a metric")
    assert(options == nil or type(options) == "table", "expected metric update options table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "mask" or name == "sample_weight", "unknown metric update option: " .. tostring(name))
    end
    if self._multi_class == "ovo" and options.sample_weight ~= nil then
        error("sample_weight is not supported with multi_class = \"ovo\"", 2)
    end
    local target_state = tensor.state(targets)
    assert(target_state and dtype.is_integer(target_state.buffer.dtype),
        "metric expects ranking integer targets")
    local device = common.validate_metric_device(target_state.buffer.device)
    local input_state = tensor.state(predictions)
    assert(input_state, "ranking metric expects floating-point prediction scores")
    assert(dtype.is_floating(input_state.buffer.dtype), "ranking metric expects floating-point prediction scores")
    assert(input_state.buffer.device == device, "metric tensors must share a device")
    local labels = common.target_labels(targets, device)
    local mask = common.mask_flags(options.mask, target_state, device)
    local weights = common.sample_weights(options.sample_weight, target_state, device)
    local active = common.active_indices(labels, mask, self._ignore)

    local input_rank, target_rank = #input_state.shape, #target_state.shape
    if input_rank == target_rank then
        assert(layout.same_shape(input_state.shape, target_state.shape),
            "binary ranking scores must match the target shape")
        if self._format ~= nil then assert(self._format == "binary", "ranking input format changed between updates") end
        assert(self._configured_classes == nil or self._configured_classes == 2,
            "binary ranking scores require num_classes = 2")
        assert(not self._multi_class_configured,
            "multi_class applies only to multiclass ranking metrics")
        assert(self._average ~= "micro",
            "micro averaging requires multiclass class-axis ranking scores")
        assert(self._positive_label == 1 or self._positive_label == 2,
            "positive_label must be 1 or 2 for one-based binary ranking")
        local raw = predictions:to_table({ flat = true })
        local scores, binary_labels, binary_weights = {}, {}, {}
        for _, index in ipairs(active) do
            local weight = weights and weights[index] or 1
            if weight > 0 then
                local label = labels[index]
                local score = tonumber(raw[index])
                assert(label == 1 or label == 2, "binary ranking targets must be class IDs 1 or 2")
                assert(score == score and math.abs(score) < math.huge, "ranking prediction scores must be finite")
                scores[#scores + 1] = score
                binary_labels[#binary_labels + 1] = label == self._positive_label and 1 or 0
                binary_weights[#binary_weights + 1] = weight
            end
        end
        if self._thresholds ~= nil then
            local threshold_count = #self._thresholds
            local increments = init_bin_counts(1, threshold_count)
            for index = 1, #scores do
                local score = scores[index]
                for t = 1, threshold_count do
                    add_bin_count(increments, 1, t, score >= self._thresholds[t],
                        binary_labels[index] == 1, binary_weights[index])
                end
            end
            if self._bin_counts == nil then self._bin_counts = init_bin_counts(1, threshold_count) end
            merge_bin_counts(self._bin_counts, increments)
        else
            for index = 1, #scores do
                self._scores[#self._scores + 1] = scores[index]
                self._labels[#self._labels + 1] = binary_labels[index]
                self._weights[#self._weights + 1] = binary_weights[index]
            end
        end
        self._format, self._classes = "binary", 2
    elseif input_rank == target_rank + 1 then
        assert(not self._positive_configured, "positive_label applies only to binary ranking metrics")
        if self._format ~= nil then
            assert(self._format == "multiclass", "ranking input format changed between updates")
        end
        if self._mode == "roc_auc" and self._max_fpr ~= nil and self._max_fpr ~= 1 then
            error("max_fpr is only supported for binary ROC AUC", 2)
        end
        local axis = layout.index(self._axis or input_rank, input_rank, "metric class axis")
        local outer = {}
        for dimension = 1, input_rank do
            if dimension ~= axis then outer[#outer + 1] = input_state.shape[dimension] end
        end
        assert(layout.same_shape(outer, target_state.shape),
            "target shape must match scores without the class axis")
        local classes = input_state.shape[axis]
        assert(classes >= 2, "multiclass ranking requires at least two classes")
        assert(self._configured_classes == nil or self._configured_classes == classes,
            "logits class count does not match num_classes")
        if self._classes ~= nil then assert(self._classes == classes, "ranking class count changed between updates") end
        local permutation = {}
        for dimension = 1, input_rank do
            if dimension ~= axis then permutation[#permutation + 1] = dimension end
        end
        permutation[#permutation + 1] = axis
        local ordered = predictions:permute(permutation):contiguous()
        local raw = ordered:to_table({ flat = true })
        local use_logits = self._from_logits
        if use_logits == nil then
            use_logits = false
            for _, sample in ipairs(active) do
                if weights == nil or weights[sample] > 0 then
                    local offset = (sample - 1) * classes
                    for class = 1, classes do
                        local value = tonumber(raw[offset + class])
                        assert(value == value and math.abs(value) < math.huge, "ranking prediction scores must be finite")
                        if value < 0 or value > 1 then use_logits = true end
                    end
                end
            end
        else
            for _, sample in ipairs(active) do
                if weights == nil or weights[sample] > 0 then
                    local offset = (sample - 1) * classes
                    for class = 1, classes do
                        local value = tonumber(raw[offset + class])
                        assert(value == value and math.abs(value) < math.huge, "ranking prediction scores must be finite")
                    end
                end
            end
        end
        local batch_scores, batch_targets, batch_weights = {}, {}, {}
        for _, sample in ipairs(active) do
            local weight = weights and weights[sample] or 1
            if weight > 0 then
            local label = labels[sample]
            assert(label >= 1 and label <= classes, "ranking target class ID is outside the class range")
            local offset = (sample - 1) * classes
            local row = {}
            if use_logits then
                local maximum = -math.huge
                for class = 1, classes do
                    local value = tonumber(raw[offset + class])
                    row[class] = value
                    if value > maximum then maximum = value end
                end
                local total = 0
                for class = 1, classes do
                    row[class] = math.exp(row[class] - maximum)
                    total = total + row[class]
                end
                for class = 1, classes do
                    batch_scores[#batch_scores + 1] = row[class] / total
                end
            else
                for class = 1, classes do batch_scores[#batch_scores + 1] = tonumber(raw[offset + class]) end
            end
            batch_targets[#batch_targets + 1] = label
            batch_weights[#batch_weights + 1] = weight
            end
        end
        if self._thresholds ~= nil then
            local threshold_count = #self._thresholds
            local increments = init_bin_counts(classes, threshold_count)
            for index = 1, #batch_targets do
                local offset = (index - 1) * classes
                local label, weight = batch_targets[index], batch_weights[index]
                for class = 1, classes do
                    local score = batch_scores[offset + class]
                    for t = 1, threshold_count do
                        add_bin_count(increments, class, t, score >= self._thresholds[t],
                            label == class, weight)
                    end
                end
            end
            if self._bin_counts == nil then self._bin_counts = init_bin_counts(classes, threshold_count) end
            merge_bin_counts(self._bin_counts, increments)
        else
            for index = 1, #batch_scores do self._scores[#self._scores + 1] = batch_scores[index] end
            for index = 1, #batch_targets do self._targets[#self._targets + 1] = batch_targets[index] end
            for index = 1, #batch_weights do self._weights[#self._weights + 1] = batch_weights[index] end
        end
        self._format, self._classes = "multiclass", classes
    else
        error("ranking predictions must match targets for binary scores or add one class axis for multiclass scores", 2)
    end
    return self
end

local function binary_curve_points(scores, labels, drop_intermediate, mode, weights)
    local positives, negatives = 0, 0
    for index = 1, #labels do
        local weight = weights and weights[index] or 1
        if labels[index] == 1 then positives = positives + weight else negatives = negatives + weight end
    end
    local ordered = sorted_pairs(scores, labels, weights)
    local fps, tps, thresholds = {}, {}, {}
    local true_positive, false_positive, index = 0, 0, 1
    while index <= #ordered do
        local score = ordered[index].score
        while index <= #ordered and ordered[index].score == score do
            if ordered[index].positive then true_positive = true_positive + ordered[index].weight
            else false_positive = false_positive + ordered[index].weight end
            index = index + 1
        end
        thresholds[#thresholds + 1] = score
        tps[#tps + 1] = true_positive
        fps[#fps + 1] = false_positive
    end
    if drop_intermediate and #fps > 2 then
        local kept_fps, kept_tps, kept_thresholds = {}, {}, {}
        for position = 1, #fps do
            local keep = position == 1 or position == #fps
            if not keep then
                if mode == "roc_curve" then
                    keep = (fps[position + 1] - 2 * fps[position] + fps[position - 1] ~= 0)
                        or (tps[position + 1] - 2 * tps[position] + tps[position - 1] ~= 0)
                else
                    keep = (tps[position] ~= tps[position - 1])
                        or (tps[position + 1] ~= tps[position])
                end
            end
            if keep then
                kept_fps[#kept_fps + 1] = fps[position]
                kept_tps[#kept_tps + 1] = tps[position]
                kept_thresholds[#kept_thresholds + 1] = thresholds[position]
            end
        end
        fps, tps, thresholds = kept_fps, kept_tps, kept_thresholds
    end
    return { fps = fps, tps = tps, thresholds = thresholds, positives = positives, negatives = negatives }
end

local function roc_curve_binary(scores, labels, drop_intermediate, weights)
    if #scores == 0 then return { false_positive_rate = {}, true_positive_rate = {}, thresholds = {} } end
    local points = binary_curve_points(scores, labels, drop_intermediate, "roc_curve", weights)
    local false_positive_rate, true_positive_rate, thresholds = { 0 }, { 0 }, { math.huge }
    for index = 1, #points.thresholds do
        thresholds[#thresholds + 1] = points.thresholds[index]
        false_positive_rate[#false_positive_rate + 1] = points.negatives > 0
            and points.fps[index] / points.negatives or 0
        true_positive_rate[#true_positive_rate + 1] = points.positives > 0
            and points.tps[index] / points.positives or 0
    end
    return { false_positive_rate = false_positive_rate, true_positive_rate = true_positive_rate,
        thresholds = thresholds }
end

local function precision_recall_curve_binary(scores, labels, drop_intermediate, weights)
    if #scores == 0 then return { precision = {}, recall = {}, thresholds = {} } end
    local points = binary_curve_points(scores, labels, drop_intermediate, "precision_recall_curve", weights)
    local precision, recall, thresholds = {}, {}, {}
    for index = #points.thresholds, 1, -1 do
        local true_positive, false_positive = points.tps[index], points.fps[index]
        local denominator = true_positive + false_positive
        precision[#precision + 1] = denominator > 0 and true_positive / denominator or 0
        recall[#recall + 1] = points.positives > 0 and true_positive / points.positives or 1
        thresholds[#thresholds + 1] = points.thresholds[index]
    end
    precision[#precision + 1] = 1
    recall[#recall + 1] = 0
    return { precision = precision, recall = recall, thresholds = thresholds }
end

local function bin_ratio(numerator, denominator)
    return denominator > 0 and numerator / denominator or 0
end

local function binned_roc_curve(counts, thresholds)
    local false_positive_rate, true_positive_rate, output_thresholds = {}, {}, {}
    for index = #thresholds, 1, -1 do
        local entry = counts[index]
        false_positive_rate[#false_positive_rate + 1] = bin_ratio(entry.fp, entry.fp + entry.tn)
        true_positive_rate[#true_positive_rate + 1] = bin_ratio(entry.tp, entry.tp + entry.fn)
        output_thresholds[#output_thresholds + 1] = thresholds[index]
    end
    return { false_positive_rate = false_positive_rate, true_positive_rate = true_positive_rate,
        thresholds = output_thresholds }
end

local function binned_precision_recall_curve(counts, thresholds)
    local precision, recall, output_thresholds = {}, {}, {}
    for index = 1, #thresholds do
        local entry = counts[index]
        precision[#precision + 1] = bin_ratio(entry.tp, entry.tp + entry.fp)
        recall[#recall + 1] = bin_ratio(entry.tp, entry.tp + entry.fn)
        output_thresholds[#output_thresholds + 1] = thresholds[index]
    end
    precision[#precision + 1] = 1
    recall[#recall + 1] = 0
    return { precision = precision, recall = recall, thresholds = output_thresholds }
end

function methods:compute()
    if self._mode == "roc_curve" or self._mode == "precision_recall_curve" then
        local curve_fn = self._mode == "roc_curve" and roc_curve_binary or precision_recall_curve_binary
        if self._format == nil then
            if self._mode == "roc_curve" then
                return { false_positive_rate = {}, true_positive_rate = {}, thresholds = {} }
            end
            return { precision = {}, recall = {}, thresholds = {} }
        end
        if self._thresholds ~= nil then
            if self._bin_counts == nil then
                self._bin_counts = init_bin_counts(self._format == "binary" and 1 or self._classes,
                    #self._thresholds)
            end
            local binned_fn = self._mode == "roc_curve" and binned_roc_curve or binned_precision_recall_curve
            if self._format == "binary" then return binned_fn(self._bin_counts[1], self._thresholds) end
            local curves = {}
            for class = 1, self._classes do
                curves[class] = binned_fn(self._bin_counts[class], self._thresholds)
            end
            return curves
        end
        if self._format == "binary" then
            return curve_fn(self._scores, self._labels, self._drop_intermediate, self._weights)
        end
        local classes, samples, curves = self._classes, #self._targets, {}
        for class = 1, classes do
            local class_scores, class_labels, class_weights = {}, {}, {}
            for sample = 1, samples do
                class_scores[sample] = self._scores[(sample - 1) * classes + class]
                class_labels[sample] = self._targets[sample] == class and 1 or 0
                class_weights[sample] = self._weights[sample] or 1
            end
            curves[class] = curve_fn(class_scores, class_labels, self._drop_intermediate, class_weights)
        end
        return curves
    end
    local function_class = metric_for(self._mode)
    local max_fpr = self._mode == "roc_auc" and self._max_fpr or nil
    if self._format == nil then
        if self._average == "none" and self._classes ~= nil then
            local zeros = {}
            for index = 1, self._classes do zeros[index] = 0 end
            return zeros
        end
        return 0
    end
    if self._format == "binary" then
        if max_fpr ~= nil then return function_class(self._scores, self._labels, self._weights, max_fpr) end
        return function_class(self._scores, self._labels, self._weights)
    end
    local classes = self._classes
    local samples = #self._targets
    local scores = {}
    if self._average == "micro" then
        local flat_scores, flat_labels, flat_weights = {}, {}, {}
        for sample = 1, samples do
            local weight = self._weights[sample] or 1
            local offset = (sample - 1) * classes
            for class = 1, classes do
                flat_scores[#flat_scores + 1] = self._scores[offset + class]
                flat_labels[#flat_labels + 1] = self._targets[sample] == class and 1 or 0
                flat_weights[#flat_weights + 1] = weight
            end
        end
        if max_fpr ~= nil then return function_class(flat_scores, flat_labels, flat_weights, max_fpr) end
        return function_class(flat_scores, flat_labels, flat_weights)
    end
    if self._multi_class == "ovo" then
        local present = {}
        for class = 1, classes do
            for sample = 1, samples do
                if self._targets[sample] == class then
                    present[#present + 1] = class
                    break
                end
            end
        end
        if #present < 2 then return 0 end
        local pair_scores, pair_weights = {}, {}
        for left = 1, #present - 1 do
            for right = left + 1, #present do
                local a, b = present[left], present[right]
                local scores_a, scores_b, labels_a, labels_b = {}, {}, {}, {}
                local pair_count = 0
                for sample = 1, samples do
                    local target = self._targets[sample]
                    if target == a or target == b then
                        pair_count = pair_count + 1
                        local offset = (sample - 1) * classes
                        scores_a[#scores_a + 1] = self._scores[offset + a]
                        scores_b[#scores_b + 1] = self._scores[offset + b]
                        labels_a[#labels_a + 1] = target == a and 1 or 0
                        labels_b[#labels_b + 1] = target == b and 1 or 0
                    end
                end
                local score_a = binary_roc_auc(scores_a, labels_a, nil, nil)
                local score_b = binary_roc_auc(scores_b, labels_b, nil, nil)
                pair_scores[#pair_scores + 1] = (score_a + score_b) / 2
                pair_weights[#pair_weights + 1] = pair_count / samples
            end
        end
        if self._average == "macro" then
            local sum = 0
            for index = 1, #pair_scores do sum = sum + pair_scores[index] end
            return sum / #pair_scores
        end
        local weighted_sum, weight_sum = 0, 0
        for index = 1, #pair_scores do
            weighted_sum = weighted_sum + pair_scores[index] * pair_weights[index]
            weight_sum = weight_sum + pair_weights[index]
        end
        return weight_sum > 0 and weighted_sum / weight_sum or 0
    end
    if self._average == "none" then
        for class = 1, classes do
            local class_scores, class_labels, class_weights = {}, {}, {}
            for sample = 1, samples do
                class_scores[sample] = self._scores[(sample - 1) * classes + class]
                class_labels[sample] = self._targets[sample] == class and 1 or 0
                class_weights[sample] = self._weights[sample] or 1
            end
            scores[class] = function_class(class_scores, class_labels, class_weights)
        end
        return scores
    end
    local values, supports = {}, {}
    local sum, weight_sum, count = 0, 0, 0
    for class = 1, classes do
        local class_scores, class_labels, class_weights = {}, {}, {}
        local support, negatives = 0, 0
        for sample = 1, samples do
            local weight = self._weights[sample] or 1
            class_scores[sample] = self._scores[(sample - 1) * classes + class]
            local positive = self._targets[sample] == class
            class_labels[sample] = positive and 1 or 0
            class_weights[sample] = weight
            if positive then support = support + weight else negatives = negatives + weight end
        end
        if support > 0 and (self._mode ~= "roc_auc" or negatives > 0) then
            local value = max_fpr ~= nil and function_class(class_scores, class_labels, class_weights, max_fpr)
                or function_class(class_scores, class_labels, class_weights)
            sum = sum + value
            weight_sum = weight_sum + support
            count = count + 1
            if self._average == "weighted" then values[#values + 1], supports[#supports + 1] = value, support end
        end
    end
    if count == 0 then return 0 end
    if self._average == "macro" then return sum / count end
    if weight_sum == 0 then return 0 end
    local weighted = 0
    for index = 1, #values do weighted = weighted + values[index] * supports[index] / weight_sum end
    return weighted
end

function methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    self._scores, self._labels, self._targets, self._weights = {}, {}, {}, {}
    self._bin_counts = nil
    self._format = nil
    self._classes = self._configured_classes
    return self
end

function ranking.roc_auc(options)
    return new(options, "roc_auc")
end

function ranking.average_precision(options)
    return new(options, "average_precision")
end

function ranking.roc_curve(options)
    return new(options, "roc_curve")
end

function ranking.precision_recall_curve(options)
    return new(options, "precision_recall_curve")
end


local discounted_methods = {}

local function new_discounted(options, normalized, label)
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "k", "unknown metric option: " .. tostring(name))
    end
    local k = options.k
    if k ~= nil then k = common.positive_integer(k, label .. " k") end
    return setmetatable({ _k = k, _sum = 0, _weight = 0, _normalized = normalized, _label = label },
        { __index = discounted_methods })
end

local function ndcg_discount(rank)
    return 1 / math.log(rank + 1, 2)
end

local function discounted_row(active, scores, targets, k)
    if #active == 0 then return 0, 0 end
    local items = {}
    local total_relevance = 0
    for _, index in ipairs(active) do
        local relevance = targets[index]
        items[#items + 1] = { score = scores[index], relevance = relevance, index = index }
        total_relevance = total_relevance + relevance
    end
    if total_relevance == 0 then return 0, 0 end
    table.sort(items, function(left, right)
        if left.score ~= right.score then return left.score > right.score end
        return left.index < right.index
    end)
    local dcg, position = 0, 1
    local cursor = 1
    while cursor <= #items do
        local group_score = items[cursor].score
        local stop = cursor
        while stop + 1 <= #items and items[stop + 1].score == group_score do stop = stop + 1 end
        local group_size = stop - cursor + 1
        local relevance_sum, discount_sum = 0, 0
        for offset = 0, group_size - 1 do
            relevance_sum = relevance_sum + items[cursor + offset].relevance
            local rank = position + offset
            if k == nil or rank <= k then discount_sum = discount_sum + ndcg_discount(rank) end
        end
        dcg = dcg + (relevance_sum / group_size) * discount_sum
        position = position + group_size
        cursor = stop + 1
    end
    local ideal = {}
    for _, index in ipairs(active) do ideal[#ideal + 1] = targets[index] end
    table.sort(ideal, function(left, right) return left > right end)
    local count = k == nil and #ideal or math.min(k, #ideal)
    local idcg = 0
    for rank = 1, count do idcg = idcg + ideal[rank] * ndcg_discount(rank) end
    return dcg, idcg
end

function discounted_methods:update(predictions, targets, options)
    capture.require_eager("updating a metric")
    replay.reject("updating a metric")
    assert(options == nil or type(options) == "table", "expected metric update options table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "mask" or name == "sample_weight", "unknown metric update option: " .. tostring(name))
    end
    local label = self._label
    local prediction_state = tensor.state(predictions)
    local target_state = tensor.state(targets)
    assert(prediction_state and dtype.is_floating(prediction_state.buffer.dtype),
        label .. " expects floating-point prediction scores")
    assert(target_state and (dtype.is_floating(target_state.buffer.dtype)
        or dtype.is_integer(target_state.buffer.dtype)), label .. " expects numeric relevance targets")
    local device = common.validate_metric_device(target_state.buffer.device)
    assert(prediction_state.buffer.device == device, "metric tensors must share a device")
    assert(layout.same_shape(prediction_state.shape, target_state.shape),
        label .. " predictions and targets must have the same shape")
    local rank = #target_state.shape
    assert(rank >= 1 and target_state.shape[rank] > 0, label .. " expects a non-empty final item axis")
    local items, rows = target_state.shape[rank], 1
    local leading_shape = {}
    for axis = 1, rank - 1 do
        leading_shape[axis] = target_state.shape[axis]
        rows = rows * target_state.shape[axis]
    end
    assert(rows > 0, label .. " leading dimensions must be positive")
    local scores_raw = prediction_state.shape
    local predicted = predictions:detach():contiguous():to_table({ flat = true })
    local expected = targets:detach():contiguous():to_table({ flat = true })
    local scores, relevances = {}, {}
    for index = 1, prediction_state.count do
        local score, relevance = tonumber(predicted[index]), tonumber(expected[index])
        assert(score == score and math.abs(score) < math.huge, label .. " prediction scores must be finite")
        assert(relevance == relevance and math.abs(relevance) < math.huge and relevance >= 0,
            label .. " targets must be finite and non-negative")
        scores[index], relevances[index] = score, relevance
    end
    local mask = common.mask_flags(options.mask, target_state, device)
    local weights
    if options.sample_weight ~= nil then
        local weight_state = tensor.state(options.sample_weight)
        assert(weight_state and weight_state.buffer.device == device
            and (dtype.is_floating(weight_state.buffer.dtype) or dtype.is_integer(weight_state.buffer.dtype)),
            label .. " sample_weight must be a numeric tensor")
        local function weight_shape_matches()
            if rank == 1 and (weight_state.count == 1) then return true end
            return layout.same_shape(weight_state.shape, leading_shape)
        end
        assert(weight_shape_matches(), label .. " sample_weight must match leading target dimensions")
        local flat = options.sample_weight:detach():contiguous():to_table({ flat = true })
        weights = {}
        for index = 1, rows do
            local weight = tonumber(flat[index])
            assert(weight == weight and math.abs(weight) < math.huge and weight >= 0,
                label .. " sample_weight must be finite and non-negative")
            weights[index] = weight
        end
    end
    local sum, weight_sum = self._sum, self._weight
    for row = 1, rows do
        local weight = weights and weights[row] or 1
        if weight > 0 then
            local offset = (row - 1) * items
            local active = {}
            for item = 1, items do
                local index = offset + item
                if mask == nil or mask[index] then active[#active + 1] = index end
            end
            local dcg, idcg = discounted_row(active, scores, relevances, self._k)
            local value = self._normalized and (idcg > 0 and dcg / idcg or 0) or dcg
            sum = sum + weight * value
            weight_sum = weight_sum + weight
        end
    end
    self._sum, self._weight = sum, weight_sum
    return self
end

function discounted_methods:compute()
    return self._weight > 0 and self._sum / self._weight or 0
end

function discounted_methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    self._sum, self._weight = 0, 0
    return self
end

function ranking.ndcg(options)
    return new_discounted(options, true, "ndcg")
end

ranking.ndcg_score = ranking.ndcg

function ranking.dcg(options)
    return new_discounted(options, false, "dcg")
end

ranking.dcg_score = ranking.dcg

return ranking
