-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local layout = require("snowmoon.core.layout")
local loss = require("snowmoon.nn.loss")
local op = require("snowmoon.ops.registry").call

return function(log_predictions, targets, options)
    if options == nil then options = {} end
    assert(type(options) == "table", "expected KL divergence options table")
    for key in pairs(options) do
        assert(key == "axis" or key == "reduction" or key == "log_target",
            "unknown KL divergence option: " .. tostring(key))
    end
    local reduction = loss.reduction(options.reduction, "KL divergence")
    local log_target = options.log_target
    assert(log_target == nil or type(log_target) == "boolean", "KL divergence log_target must be a boolean")
    local shape
    log_predictions, targets, shape = loss.inputs(log_predictions, targets, "KL divergence")
    local axis = options.axis == nil and #shape or options.axis
    layout.index(axis, #shape, "KL divergence class axis")
    assert(shape[axis] > 0, "KL divergence requires a non-empty class axis")

    -- A class with no target mass has zero loss and zero gradient.
    local active = targets:eq(log_target and -math.huge or 0):eq(0)
    local safe_targets = op("where", active, targets, log_target and 0 or 1)
    local safe_predictions = op("where", active, log_predictions, 0)
    local probabilities = log_target and safe_targets:exp() or safe_targets
    local log_probabilities = log_target and safe_targets or safe_targets:log()
    return loss.reduce((probabilities * (log_probabilities - safe_predictions)):sum(axis), reduction)
end
