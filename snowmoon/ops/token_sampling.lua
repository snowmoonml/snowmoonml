-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local prng = require("snowmoon.core.prng")
local tensor = require("snowmoon.core.tensor")
local op = require("snowmoon.ops.registry").call
local random = require("snowmoon.ops.random")
local cumsum = require("snowmoon.ops.primitives.reductions")
local order = require("snowmoon.ops.primitives.order")
local concat = require("snowmoon.ops.primitives.concat").concat

local fields = { temperature = true, top_k = true, top_p = true, typical_p = true, min_p = true,
    min_tokens_to_keep = true, source = true, axis = true, dtype = true }

local function settings(options, shape)
    assert(options == nil or type(options) == "table", "expected token sampling options")
    options = options or {}
    for name in pairs(options) do assert(fields[name], "unknown token sampling option: " .. tostring(name)) end
    local axis = options.axis == nil and #shape or options.axis
    layout.index(axis, #shape, "vocabulary axis")
    local width = shape[axis]
    assert(width > 0, "token sampling requires a nonempty vocabulary axis")
    local top_k = options.top_k == nil and 0 or options.top_k
    assert(type(top_k) == "number" and top_k >= 0 and top_k < 2^53 and top_k % 1 == 0,
        "top_k must be a nonnegative integer")
    local top_p = options.top_p == nil and 1 or options.top_p
    assert(type(top_p) == "number" and top_p > 0 and top_p <= 1, "top_p must be in (0, 1]")
    local typical_p = options.typical_p == nil and 1 or options.typical_p
    assert(type(typical_p) == "number" and typical_p > 0 and typical_p <= 1, "typical_p must be in (0, 1]")
    local min_p = options.min_p == nil and 0 or options.min_p
    assert(type(min_p) == "number" and min_p == min_p and min_p >= 0 and min_p < 1,
        "min_p must be in [0, 1)")
    local min_keep = options.min_tokens_to_keep == nil and 1 or options.min_tokens_to_keep
    assert(type(min_keep) == "number" and min_keep >= 1 and min_keep < 2^53 and min_keep % 1 == 0,
        "min_tokens_to_keep must be a positive exact integer")
    local source = options.source
    assert(source == nil or prng.is_key(source) or prng.is_generator(source),
        "token sampling source must be a random key or generator")
    local temperature = options.temperature
    if temperature == nil then
        temperature = (source ~= nil or top_k > 1 or top_p < 1 or typical_p < 1 or min_p > 0) and 1 or 0
    end
    assert(type(temperature) == "number" and temperature >= 0 and dtype.scalar(temperature) < math.huge
        and (temperature == 0 or dtype.scalar(temperature) > 0), "temperature must be zero or positive and finite in float32")
    local format = options.dtype == nil and "int64" or options.dtype
    assert(format == "int32" or format == "int64", "token index dtype must be int32 or int64")
    assert(format ~= "int32" or width < 2^31, "token index may exceed int32; use int64")
    local limit = top_k == 0 and width or math.min(width, math.max(top_k, min_keep))
    local greedy = temperature == 0 or limit == 1
    assert(greedy or source, "stochastic token sampling requires a random key or generator in source")
    return axis, width, limit, top_p, typical_p, min_p, dtype.scalar(temperature), greedy, source, format, min_keep
end

local function nucleus(weights, axis, count, top_p, min_keep)
    local cumulative = cumsum(weights, axis)
    local limit = cumulative:slice(axis, count, count) * top_p
    local keep_count = math.min(min_keep, count)
    if keep_count > 1 then limit = op("maximum", limit, cumulative:slice(axis, keep_count, keep_count)) end
    -- Keep the token that first meets or crosses the threshold.
    local before = cumulative:slice(axis, 1, count - 1)
    local rest = op("where", op("lt", before, limit), weights:slice(axis, 2, count), 0)
    return concat({ weights:slice(axis, 1, 1), rest }, axis)
end

local function typical_filter(weights, axis, typical_p, min_keep)
    local total = weights:sum(axis, true)
    local positive_total = total:gt(0)
    local normalized = weights / op("where", positive_total, total, 1)
    local positive = normalized:gt(0)
    local safe = op("where", positive, normalized, 1)
    local log_probabilities = op("log", safe)
    local entropy = -op("where", positive, normalized * log_probabilities, 0):sum(axis, true)
    local scores = op("abs", log_probabilities + entropy)
    local _, order_indices = order.sort(scores, axis, { dtype = "int64" })
    local sorted_probabilities = op("gather", normalized, order_indices, axis)
    local cumulative = cumsum(sorted_probabilities, axis)
    local before = cumulative - sorted_probabilities
    local threshold = typical_p
    local keep_count = math.min(min_keep, weights:shape()[axis])
    if keep_count > 1 then
        threshold = op("maximum", cumulative:slice(axis, keep_count, keep_count), typical_p)
    end
    local keep = op("lt", before, threshold)
    return op("where", keep, sorted_probabilities, 0), order_indices
end

return function(logits, options)
    capture.require_eager("sampling tokens")
    local input = tensor.state(logits)
    assert(input and (input.buffer.dtype == "float32" or input.buffer.dtype == "bfloat16"),
        "token sampling expects float32 or bfloat16 logits")
    local axis, width, limit, top_p, typical_p, min_p, temperature, greedy, source, format, min_keep = settings(options, input.shape)
    logits = logits:detach()
    if input.buffer.dtype == "bfloat16" then logits = logits:cast("float32") end
    local maximum = logits:max(axis, true)
    assert(maximum:isfinite():all():get(), "token logits need a finite maximum in every row and cannot contain NaN")
    if greedy then return logits:argmax(axis, false, format) end

    local choices
    if limit < width or top_p < 1 or typical_p < 1 or (min_p > 0 and min_keep > 1) then
        logits, choices = order.topk(logits, limit, axis, { dtype = format })
    end
    local shifted
    if temperature == 1 then
        shifted = logits - maximum
    elseif temperature > 1 then
        shifted = logits / temperature - maximum / temperature
    else
        shifted = (logits - maximum) / temperature
    end
    local weights = shifted:exp()
    if min_p > 0 then
        local original = weights
        local keep = op("le", min_p, weights)
        weights = op("where", keep, weights, 0)
        if min_keep > 1 then
            local keep_count = math.min(min_keep, limit)
            local top_values = order.topk(original, keep_count, axis, { dtype = format })
            local threshold = top_values:slice(axis, keep_count, keep_count)
            weights = op("where", op("le", threshold, original), original, weights)
        end
    end
    if top_p < 1 then weights = nucleus(weights, axis, limit, top_p, min_keep) end
    if typical_p < 1 then
        local typical_indices
        weights, typical_indices = typical_filter(weights, axis, typical_p, min_keep)
        if choices then
            choices = op("gather", choices, typical_indices, axis)
        else
            choices = typical_indices
        end
    end
    local winner = random.categorical(weights, source, { axis = axis, dtype = format })
    if not choices then return winner end
    local indices = op("stack_axis", winner, axis)
    return op("gather", choices, indices, axis):select(axis, 1)
end
