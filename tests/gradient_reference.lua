-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local reference = require("tests.reference")

local function verify(name, operation, objective, ...)
    local tensors, inputs = { ... }, {}
    for i, tensor in ipairs(tensors) do inputs[i] = reference.values(tensor) end
    local actual_value = sm.no_grad(operation, ...):get()
    local expected_value = objective(unpack(inputs))
    assert(math.abs(actual_value - expected_value) < 2e-5, name .. " reference forward mismatch")
    local gradients = { sm.grad(operation)(...) }
    for slot, input in ipairs(inputs) do
        local actual = reference.values(gradients[slot])
        for index, original in ipairs(input) do
            local step = 1e-5 * math.max(1, math.abs(original))
            input[index] = original + step
            local upper = objective(unpack(inputs))
            input[index] = original - step
            local lower = objective(unpack(inputs))
            input[index] = original
            local expected = (upper - lower) / (2 * step)
            assert(math.abs(actual[index] - expected) <= 2e-5 * math.max(1, math.abs(expected)),
                ("%s input %d element %d: expected %.9g, got %.9g"):format(name, slot, index, expected, actual[index]))
        end
    end
end

local vector = sm.tensor({ 0.5, 9, -1, 9, 2, 9 }):slice(1, 1, 6, 2)
local weights = { 0.25, -1, 2 }
local weight = sm.tensor(weights)
local positive = sm.tensor({ 0.5, 1.5, 2 })
local function unary(name, scalar)
    verify(name, function(x) return (sm[name](x) * weight):sum() end, function(x)
        return weights[1] * scalar(x[1]) + weights[2] * scalar(x[2]) + weights[3] * scalar(x[3])
    end, positive)
end
unary("abs", math.abs)
unary("exp", math.exp)
unary("log", math.log)
unary("neg", function(x) return -x end)
unary("sqrt", math.sqrt)
unary("tanh", math.tanh)

local other = sm.tensor({ 1.25, 0.75, 3 })
local function binary(name, scalar)
    verify(name, function(a, b) return (sm[name](a, b) * weight):sum() end, function(a, b)
        local total = 0
        for i, x in ipairs(a) do total = total + weights[i] * scalar(x, b[i]) end
        return total
    end, positive, other)
end
binary("add", function(a, b) return a + b end)
binary("div", function(a, b) return a / b end)
binary("maximum", math.max)
binary("minimum", math.min)
binary("mul", function(a, b) return a * b end)
binary("pow", function(a, b) return a ^ b end)
binary("sub", function(a, b) return a - b end)

verify("max", function(x) return x:max() end, function(x) return math.max(unpack(x)) end, vector)
verify("where", function(a, b) return (sm.where(weight:lt(0), a, b) * weight):sum() end, function(a, b)
    return weights[1] * b[1] + weights[2] * a[2] + weights[3] * b[3]
end, positive, other)

local row = sm.tensor({ 0.5, 1, -2 }, { 1, 3 })
local column = sm.tensor({ 0.25, -0.5, 2 }, { 3, 1 })
verify("matmul", function(a, b) return a:matmul(b):sum() end, reference.dot, row, column)

verify("softmax (strided)", function(x) return (sm.nn.softmax(x) * weight):sum() end,
    function(x) return reference.dot(reference.softmax(x), weights) end, vector)

local epsilon = 1e-5
local norm = sm.nn.LayerNorm(3, epsilon)
verify("layer norm", function(x) return (norm(x) * weight):sum() end, function(x)
    local mean = (x[1] + x[2] + x[3]) / 3
    local centered = { x[1] - mean, x[2] - mean, x[3] - mean }
    local scale = math.sqrt(reference.dot(centered, centered) / 3 + epsilon)
    return reference.dot(centered, weights) / scale
end, vector)

verify("cross entropy", function(x) return sm.nn.cross_entropy(x:to("cpu"):reshape({ 1, 3 }), sm.indices({ 2 })) end,
    function(x) return -math.log(reference.softmax(x)[2]) end, vector)

local left = sm.tensor({ 2, -1 }, { 2, 1 })
local right = sm.tensor({ 3, 5, 7 }, { 1, 3 })
verify("broadcast and reuse", function(a, b) return (a * b + a):sum() end, function(a, b)
    local total = 0
    for _, x in ipairs(a) do
        for _, y in ipairs(b) do total = total + x * y + x end
    end
    return total
end, left, right)

local logits = sm.tensor({ 0.3, -0.1, 0.5, 1, 0.3, -0.4 }, { 1, 2, 3 })
verify("CTC", function(x) return sm.nn.ctc_loss(x, { { 2 } }) end, function(x)
    local first = reference.softmax({ x[1], x[2], x[3] })
    local second = reference.softmax({ x[4], x[5], x[6] })
    return -math.log(first[1] * second[2] + first[2] * second[1] + first[2] * second[2])
end, logits)

local attention = sm.nn.Attention(2, { context = 2, heads = 1, seed = 1729 })
local params = attention:parameters()
local qkv, bias = params[1], params[2]
local project, project_bias = params[3], params[4]
verify("causal attention", function(x) return attention(x):sum() end, function(x)
    local features = {}
    for time = 1, 2 do
        features[time] = {}
        for feature = 1, 6 do
            features[time][feature] = bias:get(feature)
                + qkv:get(feature, 1) * x[2 * time - 1] + qkv:get(feature, 2) * x[2 * time]
        end
    end
    local total = 0
    for time = 1, 2 do
        local row, logits_row = features[time], {}
        for past = 1, time do
            local prior = features[past]
            logits_row[past] = (row[1] * prior[3] + row[2] * prior[4]) / math.sqrt(2)
        end
        local probabilities = reference.softmax(logits_row)
        for output = 1, 2 do
            total = total + project_bias:get(output)
            for past = 1, time do
                total = total + probabilities[past] * (project:get(output, 1) * features[past][5]
                    + project:get(output, 2) * features[past][6])
            end
        end
    end
    return total
end, sm.tensor({ 0.4, -0.6, 0.3, 0.7 }, { 1, 2, 2 }))

print("PASS float64 reference gradients for smooth primitives, strided softmax, LayerNorm, cross-entropy, broadcast reuse, CTC, and attention")
