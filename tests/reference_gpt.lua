-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local softmax = require("tests.reference").softmax

local function linear(input, weight, bias)
    local output = {}
    for i, b in ipairs(bias) do
        local sum = b
        for j, value in ipairs(input) do sum = sum + weight[(i - 1) * #input + j] * value end
        output[i] = sum
    end
    return output
end

local function normalize(input, gain, bias)
    local mean, squared = 0, 0
    for _, value in ipairs(input) do mean = mean + value end
    mean = mean / #input
    for _, value in ipairs(input) do squared = squared + (value - mean)^2 end
    local deviation = math.sqrt(squared / #input + 1e-5)
    local output = {}
    for i, value in ipairs(input) do output[i] = gain[i] * (value - mean) / deviation + bias[i] end
    return output
end

local function attention(qkv, position, width, heads)
    local merged, depth = {}, width / heads
    for head = 1, heads do
        local first, last = (head - 1) * depth + 1, head * depth
        local scores = {}
        -- A position can only attend to itself and earlier positions in this sequence.
        for past = 1, position do
            local dot = 0
            for i = first, last do dot = dot + qkv[position][i] * qkv[past][width + i] end
            scores[past] = dot / math.sqrt(depth)
        end
        local probabilities = softmax(scores)
        for i = first, last do
            local sum = 0
            for past, probability in ipairs(probabilities) do
                sum = sum + probability * qkv[past][2 * width + i]
            end
            merged[i] = sum
        end
    end
    return merged
end

local function gelu(x)
    local argument = math.sqrt(2 / math.pi) * (x + 0.044715 * x^3)
    return x / (1 + math.exp(-2 * argument))
end

local function predict(tokens, w, width, heads)
    local hidden, qkv, logits = {}, {}, {}
    for position, token in ipairs(tokens) do
        local row = {}
        for i = 1, width do
            row[i] = w.tokens[(token - 1) * width + i] + w.positions[(position - 1) * width + i]
        end
        hidden[position] = row
        qkv[position] = linear(normalize(row, w.attention_gain, w.attention_bias), w.qkv, w.qkv_bias)
    end
    for position, row in ipairs(hidden) do
        local attended = attention(qkv, position, width, heads)
        local projected = linear(attended, w.project, w.project_bias)
        for i, value in ipairs(projected) do row[i] = row[i] + value end
        local expanded = linear(normalize(row, w.feed_gain, w.feed_bias), w.expand, w.expand_bias)
        for i, value in ipairs(expanded) do expanded[i] = gelu(value) end
        local contracted = linear(expanded, w.contract, w.contract_bias)
        for i, value in ipairs(contracted) do row[i] = row[i] + value end
        logits[position] = linear(normalize(row, w.final_gain, w.final_bias), w.head, w.head_bias)
    end
    return logits
end

-- All arithmetic uses Lua numbers and plain tables, independent of the tensor engine.
return function(inputs, labels, weights, width, heads)
    local logits, loss, count = {}, 0, 0
    for batch, tokens in ipairs(inputs) do
        for position, row in ipairs(predict(tokens, weights, width, heads)) do
            local largest = math.max(unpack(row))
            local total = 0
            for _, logit in ipairs(row) do
                total = total + math.exp(logit - largest)
                logits[#logits + 1] = logit
            end
            loss = loss + (largest - row[labels[batch][position]]) + math.log(total)
            count = count + 1
        end
    end
    return loss / count, logits
end
