-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local tensor = require("snowmoon.core.tensor")

-- The small reference accumulates in Lua numbers. The operator receives a
-- fixed mask so its arithmetic is independent of the GPU's dropout code.
local function scalar(snapshot)
    local time, depth = snapshot.time, 64
    local function host(value)
        local copy = value:to("cpu")
        return copy, tensor.state(copy).buffer.data
    end
    local query, q = host(snapshot.inputs[1])
    local key, k = host(snapshot.inputs[2])
    local value, v = host(snapshot.inputs[3])
    local gradient, dy = host(snapshot.gradient)
    assert(query:numel() == time * depth, "expected one batch item and one head in the scalar reference")
    local ones = {}
    for i = 1, time * time do ones[i] = 1 end
    local mask = sm.tensor(ones, { time, time })
    if snapshot.dropout then mask = sm.nn.dropout(mask, snapshot.dropout, snapshot.seed) end
    local drop = tensor.state(mask).buffer.data
    local output, dq, dk, dv = {}, {}, {}, {}
    for i = 1, time * depth do output[i], dq[i], dk[i], dv[i] = 0, 0, 0, 0 end

    local divisor = math.sqrt(depth)
    for i = 0, time - 1 do
        local a = i * depth
        local scores, upstream, maximum = {}, {}, -math.huge
        for j = 0, i do
            local b, logit, dp = j * depth, 0, 0
            for d = 0, depth - 1 do
                logit = logit + q[a + d] * k[b + d]
                dp = dp + dy[a + d] * v[b + d]
            end
            scores[j], upstream[j] = logit / divisor, dp * drop[i * time + j]
            maximum = math.max(maximum, scores[j])
        end
        local total = 0
        for j = 0, i do
            scores[j] = math.exp(scores[j] - maximum)
            total = total + scores[j]
        end
        local row_sum = 0
        for j = 0, i do row_sum = row_sum + scores[j] / total * upstream[j] end
        for j = 0, i do
            local b = j * depth
            local p = scores[j] / total
            local dropped = p * drop[i * time + j]
            local ds = p * (upstream[j] - row_sum) / divisor
            for d = 0, depth - 1 do
                local x, y = a + d + 1, b + d + 1
                output[x] = output[x] + dropped * v[b + d]
                dq[x] = dq[x] + ds * k[b + d]
                dk[y] = dk[y] + ds * q[a + d]
                dv[y] = dv[y] + dropped * dy[a + d]
            end
        end
    end
    -- Keep the host tensor owners live while reading their FFI pointers.
    local shape = gradient:shape()
    assert(key:numel() == value:numel() and mask:numel() == time * time)
    local result = {}
    for i, values in ipairs({ output, dq, dk, dv }) do
        result[i] = sm.tensor(values, shape, { device = snapshot.gradient:device() })
    end
    return result
end

local function rounded(snapshot)
    local q, k, v = unpack(snapshot.inputs)
    local time = snapshot.time
    local values = {}
    for row = 1, time do
        for column = 1, time do values[#values + 1] = column <= row and 1 or 0 end
    end
    local function round(value)
        return value:cast("bfloat16"):cast("float32")
    end
    local function product(left, right)
        return round(left):matmul(round(right))
    end
    local scores = product(q, k:transpose(3, 4))
    local mask = sm.tensor(values, { time, time }, { device = "cuda" })
    local p = require("snowmoon.ops.composites.causal_softmax")(scores, 8, mask)
    local dy = snapshot.gradient
    local dp = product(dy, v:transpose(3, 4))
    local dropped = p
    if snapshot.dropout then
        dropped = sm.nn.dropout(p, snapshot.dropout, snapshot.seed)
        dp = sm.nn.dropout(dp, snapshot.dropout, snapshot.seed)
    end
    local ds = p * (dp - (p * dp):sum(4, true)) / 8
    return { product(dropped, v), product(ds, k), product(ds:transpose(3, 4), q),
        product(dropped:transpose(3, 4), dy) }
end

return { scalar = scalar, rounded = rounded }
