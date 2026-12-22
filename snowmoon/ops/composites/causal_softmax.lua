-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local causal_mask = require("snowmoon.ops.composites.causal_mask")
local dropout = require("snowmoon.ops.composites.dropout")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local softmax = require("snowmoon.ops.composites.softmax").softmax
local tensor = require("snowmoon.core.tensor")

return function(scores, divisor, causal, probability, seed)
    local state = tensor.state(scores)
    local time = state.shape[4]
    -- Every square attention matrix uses the same lower-triangular mask.
    if state.buffer.device == "cuda" and state.buffer.dtype == "float32" and not capture.current()
        and not registry.higher_order()
        and time > 128 and time <= 1024 and state.shape[3] == time and state.count > 0 and layout.is_contiguous(state) then
        return registry.call("softmax_rows", scores, divisor, probability, seed)
    end
    local mask = causal or causal_mask(scores, time, time, 0)
    if mask:shape()[1] ~= time then mask = mask:slice(1, 1, time):slice(2, 1, time) end
    local weights = softmax(registry.call("where", mask, scores / divisor, -math.huge), 4)
    if probability ~= nil then return dropout(weights, probability, seed) end
    return weights
end
