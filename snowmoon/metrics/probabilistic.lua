-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local common = require("snowmoon.metrics.common")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local probabilistic = {}
local methods = {}

local modes = { brier = true, log_loss = true }

local function new(options, mode)
    assert(modes[mode], "unknown probabilistic metric mode")
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    for name in pairs(options) do
        local allowed = name == "num_classes" or name == "axis" or name == "ignore_index"
            or name == "from_logits" or (mode == "log_loss" and name == "epsilon")
        assert(allowed, "unknown metric option: " .. tostring(name))
    end
    local classes = common.positive_integer(options.num_classes, "num_classes")
    assert(classes >= 2, "probabilistic metric num_classes must be at least 2")
    local axis = options.axis
    if axis ~= nil then axis = common.positive_integer(axis, "axis") end
    local ignore = options.ignore_index
    if ignore ~= nil then ignore = common.integer(ignore, "ignore_index") end
    local from_logits = options.from_logits
    assert(from_logits == nil or type(from_logits) == "boolean",
        "probabilistic from_logits must be nil or boolean")
    local epsilon = options.epsilon
    if epsilon == nil then epsilon = 1e-15 end
    assert(type(epsilon) == "number" and epsilon > 0 and epsilon < 1,
        "probabilistic epsilon must be in (0, 1)")
    return setmetatable({
        _mode = mode, _classes = classes, _axis = axis, _ignore = ignore,
        _from_logits = from_logits, _epsilon = epsilon, _sum = 0, _weight = 0,
    }, { __index = methods })
end

local function row_values(raw, start, classes, from_logits)
    local values = {}
    if from_logits then
        local maximum = raw[start]
        for class = 2, classes do
            local value = raw[start + class - 1]
            if value > maximum then maximum = value end
        end
        local total = 0
        for class = 1, classes do
            local value = math.exp(raw[start + class - 1] - maximum)
            values[class] = value
            total = total + value
        end
        for class = 1, classes do values[class] = values[class] / total end
    else
        for class = 1, classes do values[class] = raw[start + class - 1] end
    end
    return values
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
        "probabilistic metric expects integer targets")
    local device = common.validate_metric_device(target_state.buffer.device)
    local prediction_state = tensor.state(predictions)
    assert(prediction_state and dtype.is_floating(prediction_state.buffer.dtype),
        "probabilistic metric expects floating-point predictions")
    assert(prediction_state.buffer.device == device, "metric tensors must share a device")
    local rank = #prediction_state.shape
    assert(rank == #target_state.shape + 1, "probabilistic predictions need one class axis")
    local axis = self._axis or rank
    layout.index(axis, rank, "probabilistic class axis")
    assert(prediction_state.shape[axis] == self._classes,
        "probabilistic predictions class axis must equal num_classes")
    local outer_shape = {}
    for dimension = 1, rank do
        if dimension ~= axis then outer_shape[#outer_shape + 1] = prediction_state.shape[dimension] end
    end
    assert(layout.same_shape(outer_shape, target_state.shape),
        "probabilistic prediction shape must match target shape without the class axis")
    local ordered = predictions
    if axis ~= rank then
        local permutation = {}
        for dimension = 1, rank do
            if dimension ~= axis then permutation[#permutation + 1] = dimension end
        end
        permutation[#permutation + 1] = axis
        ordered = predictions:permute(permutation):contiguous()
    end
    local raw = ordered:detach():to_table({ flat = true })
    local labels = common.target_labels(targets, device)
    local mask = common.mask_flags(options.mask, target_state, device)
    local weights = common.sample_weights(options.sample_weight, target_state, device)
    local active = common.active_indices(labels, mask, self._ignore)
    local classes = self._classes
    local sum, weight = self._sum, self._weight
    for _, index in ipairs(active) do
        local sample_weight = weights and weights[index] or 1
        if sample_weight > 0 then
            local label = labels[index]
            assert(label >= 1 and label <= classes and label % 1 == 0,
                "probabilistic target ID is outside the class range")
            local values = row_values(raw, (index - 1) * classes + 1, classes, self._from_logits)
            if self._mode == "brier" then
                local squared = 0
                for class = 1, classes do
                    local target = class == label and 1 or 0
                    local difference = values[class] - target
                    squared = squared + difference * difference
                end
                assert(squared == squared and math.abs(squared) < math.huge,
                    "probabilistic metric values must remain finite")
                sum = sum + sample_weight * squared
                weight = weight + sample_weight * classes
            else
                local probability = values[label]
                assert(probability == probability and probability >= 0,
                    "log_loss probabilities must be finite and non-negative")
                local clipped = math.max(probability, self._epsilon)
                local value = -math.log(clipped)
                assert(value == value and math.abs(value) < math.huge,
                    "log_loss value must remain finite")
                sum = sum + sample_weight * value
                weight = weight + sample_weight
            end
        end
    end
    self._sum, self._weight = sum, weight
    return self
end

function methods:compute()
    if self._weight == 0 then return 0 end
    return self._sum / self._weight
end

function probabilistic.brier_score(options) return new(options, "brier") end
function probabilistic.log_loss(options) return new(options, "log_loss") end

return probabilistic
