-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local common = require("snowmoon.metrics.common")
local confusion_metrics = require("snowmoon.metrics.confusion")
local replay = require("snowmoon.core.replay")

local report = {}
local methods = {}

local option_fields = {
    num_classes = true, axis = true, ignore_index = true, labels = true, zero_division = true,
}

local function zero_scores()
    return { precision = 0, recall = 0, f1 = 0 }
end

local function new(options)
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    for name in pairs(options) do
        assert(option_fields[name], "unknown metric option: " .. tostring(name))
    end
    local classes = common.positive_integer(options.num_classes, "num_classes")
    assert(classes >= 2, "classification_report num_classes must be at least 2")
    local selected
    if options.labels ~= nil then
        assert(type(options.labels) == "table", "classification_report labels must be a list of class IDs")
        assert(#options.labels > 0, "classification_report labels must be non-empty")
        local seen = {}
        selected = {}
        for index = 1, #options.labels do
            local id = common.positive_integer(options.labels[index], "labels[" .. index .. "]")
            assert(id <= classes, "classification_report label ID is outside the class range")
            assert(not seen[id], "classification_report labels must be unique")
            seen[id] = true
            selected[index] = id
        end
    end
    local zero_division = options.zero_division
    if zero_division == nil or zero_division == "warn" then zero_division = 0 end
    assert(zero_division == 0 or zero_division == 1,
        "classification_report zero_division must be 0, 1, or 'warn'")
    local matrix = confusion_metrics.confusion_matrix({
        num_classes = classes, axis = options.axis, ignore_index = options.ignore_index,
    })
    return setmetatable({ _classes = classes, _labels = selected, _matrix = matrix,
        _zero_division = zero_division }, { __index = methods })
end

function methods:update(predictions, targets, options)
    self._matrix:update(predictions, targets, options)
    return self
end

function methods:compute()
    capture.require_eager("computing a metric")
    replay.reject("computing a metric")
    local classes = self._classes
    local matrix = self._matrix:compute()
    local total, diagonal = 0, 0
    local row_sums, column_sums = {}, {}
    for row = 1, classes do
        local row_sum, column = 0, 0
        for index = 1, classes do
            local count = matrix[row][index]
            row_sum = row_sum + count
            total = total + count
            column_sums[index] = (column_sums[index] or 0) + count
            if index == row then diagonal = diagonal + count end
        end
        row_sums[row] = row_sum
    end
    local selected = self._labels
    if selected == nil then
        selected = {}
        for index = 1, classes do selected[index] = index end
    end
    local entries = {}
    local macro = zero_scores()
    local weighted = zero_scores()
    local micro = zero_scores()
    local macro_count, weighted_support = 0, 0
    local micro_tp, micro_support, micro_predicted = 0, 0, 0
    for index = 1, #selected do
        local id = selected[index]
        local true_positive = matrix[id][id]
        local support = row_sums[id] or 0
        local predicted = column_sums[id] or 0
        local zero_value = self._zero_division
        local precision = predicted > 0 and true_positive / predicted or zero_value
        local recall = support > 0 and true_positive / support or zero_value
        local f1 = (precision + recall) > 0 and 2 * precision * recall / (precision + recall) or zero_value
        entries[index] = {
            class_id = id, precision = precision, recall = recall, f1 = f1, support = support,
        }
        if support > 0 or predicted > 0 then
            macro_count = macro_count + 1
            macro.precision = macro.precision + precision
            macro.recall = macro.recall + recall
            macro.f1 = macro.f1 + f1
        end
        if support > 0 then
            weighted_support = weighted_support + support
            weighted.precision = weighted.precision + precision * support
            weighted.recall = weighted.recall + recall * support
            weighted.f1 = weighted.f1 + f1 * support
        end
        micro_tp = micro_tp + true_positive
        micro_support = micro_support + support
        micro_predicted = micro_predicted + predicted
    end
    if macro_count > 0 then
        macro.precision = macro.precision / macro_count
        macro.recall = macro.recall / macro_count
        macro.f1 = macro.f1 / macro_count
    end
    if weighted_support > 0 then
        weighted.precision = weighted.precision / weighted_support
        weighted.recall = weighted.recall / weighted_support
        weighted.f1 = weighted.f1 / weighted_support
    end
    local zero_value = self._zero_division
    micro.precision = micro_predicted > 0 and micro_tp / micro_predicted or zero_value
    micro.recall = micro_support > 0 and micro_tp / micro_support or zero_value
    micro.f1 = micro_predicted + micro_support > 0
        and 2 * micro_tp / (micro_predicted + micro_support) or zero_value
    return {
        accuracy = total > 0 and diagonal / total or 0,
        classes = entries,
        macro = macro,
        weighted = weighted,
        micro = micro,
    }
end

function methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    self._matrix:reset()
    return self
end

function report.classification_report(options)
    return new(options)
end

local support_methods = {}

local function support_new(options)
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    local average = options.average
    if average == nil then average = "none" end
    assert(average == "none" or average == "micro" or average == "macro" or average == "weighted",
        "precision_recall_fscore_support average must be none, micro, macro, or weighted")
    local forwarded = {}
    for key, value in pairs(options) do
        assert(key == "num_classes" or key == "axis" or key == "ignore_index" or key == "labels"
            or key == "average" or key == "zero_division", "unknown metric option: " .. tostring(key))
        if key ~= "average" then forwarded[key] = value end
    end
    local base = new(forwarded)
    return setmetatable({ _report = base, _average = average }, { __index = support_methods })
end

function support_methods:update(predictions, targets, options)
    self._report:update(predictions, targets, options)
    return self
end

function support_methods:compute()
    local data = self._report:compute()
    if self._average == "micro" then
        return data.micro.precision, data.micro.recall, data.micro.f1, nil
    end
    if self._average == "macro" then
        return data.macro.precision, data.macro.recall, data.macro.f1, nil
    end
    if self._average == "weighted" then
        return data.weighted.precision, data.weighted.recall, data.weighted.f1, nil
    end
    local precision, recall, f1, support = {}, {}, {}, {}
    for index, entry in ipairs(data.classes) do
        precision[index], recall[index], f1[index], support[index] =
            entry.precision, entry.recall, entry.f1, entry.support
    end
    return precision, recall, f1, support
end

function support_methods:reset()
    self._report:reset()
    return self
end

function report.precision_recall_fscore_support(options)
    return support_new(options)
end

return report
