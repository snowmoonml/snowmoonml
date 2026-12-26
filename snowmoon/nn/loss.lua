-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local loss = {}

function loss.inputs(predictions, targets, name)
    local input, target = tensor.state(predictions), tensor.state(targets)
    assert(input and target, name .. " expects prediction and target tensors")
    local a, b = input.buffer.dtype, target.buffer.dtype
    local function supported(format) return format == "float32" or format == "float64" or format == "bfloat16" end
    assert(supported(a) and supported(b), name .. " expects float32, float64, or bfloat16 tensors")
    assert(layout.same_shape(input.shape, target.shape), name .. " requires matching shapes")
    assert(input.buffer.device == target.buffer.device, "tensor devices must match")
    if a == "float64" or b == "float64" then
        assert(a == "float64" and b == "float64", name .. " float64 tensors must share dtype")
    end
    if a == "bfloat16" then predictions = predictions:cast("float32") end
    if b == "bfloat16" then targets = targets:cast("float32") end
    return predictions, targets, input.shape
end

function loss.reduction(reduction, name)
    if reduction == nil then return "mean" end
    assert(reduction == "mean" or reduction == "sum" or reduction == "none" or reduction == "parts",
        name .. " reduction must be 'mean', 'sum', 'none', or 'parts'")
    return reduction
end

function loss.reduce(values, reduction)
    if reduction == "none" then return values end
    if reduction == "mean" then return values:mean() end
    local total = values:sum()
    if reduction == "sum" then return total end
    local count = values:numel()
    return total, registry.call("where", total:detach(), count, count)
end

return loss
