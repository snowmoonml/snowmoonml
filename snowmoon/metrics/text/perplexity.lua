-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local common = require("snowmoon.metrics.common")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local perplexity_methods = {}

local function validate_update(options)
    capture.require_eager("updating a metric")
    replay.reject("updating a metric")
    assert(options == nil or type(options) == "table", "expected metric update options table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "mask", "unknown metric update option: " .. tostring(name))
    end
    return options
end

-- Perplexity -----------------------------------------------------------------

local function new_perplexity(options)
    assert(options == nil or type(options) == "table", "expected metric options table")
    options = options or {}
    for name in pairs(options) do
        assert(name == "axis" or name == "ignore_index", "unknown metric option: " .. tostring(name))
    end
    local axis = options.axis
    if axis ~= nil then axis = common.positive_integer(axis, "axis") end
    local ignore = options.ignore_index
    if ignore ~= nil then ignore = common.integer(ignore, "ignore_index") end
    return setmetatable({ _axis = axis, _ignore = ignore, _nll_sum = 0, _count = 0 },
        { __index = perplexity_methods })
end

function perplexity_methods:update(predictions, targets, options)
    options = validate_update(options)
    local target_state = tensor.state(targets)
    assert(target_state and dtype.is_integer(target_state.buffer.dtype),
        "perplexity expects floating-point logits and integer targets")
    local device = common.validate_metric_device(target_state.buffer.device)
    local input_state = tensor.state(predictions)
    assert(input_state ~= nil and dtype.is_floating(input_state.buffer.dtype),
        "perplexity expects floating-point logits and integer targets")
    assert(input_state.buffer.device == device, "metric tensors must share a device")
    local input_rank = #input_state.shape
    assert(input_rank == #target_state.shape + 1,
        "perplexity logits must have one additional class axis")
    local axis = layout.index(self._axis or input_rank, input_rank, "metric class axis")
    local outer, permutation = {}, {}
    for dimension = 1, input_rank do
        if dimension ~= axis then
            outer[#outer + 1], permutation[#permutation + 1] = input_state.shape[dimension], dimension
        end
    end
    assert(layout.same_shape(outer, target_state.shape),
        "perplexity target shape must match logits without the class axis")
    permutation[#permutation + 1] = axis
    local classes = input_state.shape[axis]
    assert(classes >= 1, "perplexity requires at least one class")
    local raw = predictions:permute(permutation):contiguous():to_table({ flat = true })
    local labels = common.target_labels(targets, device)
    local mask = common.mask_flags(options.mask, target_state, device)
    local active = common.active_indices(labels, mask, self._ignore)
    local nll_sum, count = 0, 0
    for _, index in ipairs(active) do
        local label = labels[index]
        assert(label >= 1 and label <= classes and label % 1 == 0,
            "perplexity target ID is outside the class range")
        local offset = (index - 1) * classes
        local maximum = -math.huge
        for class = 1, classes do
            local value = tonumber(raw[offset + class])
            assert(value == value and math.abs(value) < math.huge,
                "perplexity logits must be finite")
            if value > maximum then maximum = value end
        end
        local total = 0
        for class = 1, classes do
            total = total + math.exp(tonumber(raw[offset + class]) - maximum)
        end
        local nll = maximum + math.log(total) - tonumber(raw[offset + label])
        nll_sum = nll_sum + nll
        count = count + 1
        assert(nll_sum == nll_sum and math.abs(nll_sum) < math.huge,
            "perplexity accumulated negative log-likelihood overflowed")
    end
    self._nll_sum = self._nll_sum + nll_sum
    self._count = self._count + count
    assert(self._count < 2^53, "metric count exceeds Lua's exact integer range")
    return self
end

function perplexity_methods:compute()
    if self._count == 0 then return 0 end
    return math.exp(self._nll_sum / self._count)
end

function perplexity_methods:reset()
    capture.require_eager("resetting a metric")
    replay.reject("resetting a metric")
    self._nll_sum, self._count = 0, 0
    return self
end

return { perplexity = new_perplexity }
