-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local TinyGPT = require("examples.tiny_gpt.tiny_gpt_model")
local reference = require("tests.reference")
local evaluate = require("tests.reference_gpt")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "expected cpu or cuda")
local vocabulary, context, width, heads = 5, 4, 4, 2
local tokens = { { 1, 2, 1 }, { 3, 1, 4 } }
local labels = { { 2, 1, 4 }, { 1, 4, 5 } }
local model = TinyGPT(vocabulary, context, width, heads, device)
local weights, bindings, covered = {}, {}, {}
local seed = 9137

local function bind(name, parameter, shape, center)
    local actual = parameter:shape()
    assert(#actual == #shape, name .. " rank mismatch")
    for axis, extent in ipairs(shape) do assert(actual[axis] == extent, name .. " shape mismatch") end
    assert(not covered[parameter], name .. " was already bound")

    local values = {}
    reference.indices(shape, function(index)
        seed = seed * 48271 % 2147483647
        -- Dyadic fractions start with exactly the same float32 and float64 values.
        local value = (center or 0) + ((seed % 127) - 63) / 256
        values[#values + 1] = value
        parameter:set_(value, unpack(index))
    end)
    weights[name], covered[parameter] = values, true
    bindings[#bindings + 1] = { name = name, parameter = parameter, values = values }
end

local function bind_norm(name, layer)
    bind(name .. "_gain", layer.weight, { width }, 1)
    bind(name .. "_bias", layer.bias, { width })
end

local function bind_linear(name, layer, inputs, outputs)
    bind(name, layer.weight, { outputs, inputs })
    bind(name .. "_bias", layer.bias, { outputs })
end

sm.no_grad(function()
    bind("tokens", model.tokens.weight, { vocabulary, width })
    bind("positions", model.positions.weight, { context, width })
    bind_norm("attention", model.attention_norm)
    bind_linear("qkv", model.attention._qkv, width, 3 * width)
    bind_linear("project", model.attention._project, width, width)
    bind_norm("feed", model.feed_norm)
    bind_linear("expand", model.expand, width, 4 * width)
    bind_linear("contract", model.contract, 4 * width, width)
    bind_norm("final", model.final_norm)
    bind_linear("head", model.head, width, vocabulary)
end)
local parameters = model:parameters()
assert(#bindings == #parameters, "reference must cover every parameter tensor")
for _, parameter in ipairs(parameters) do assert(covered[parameter], "unbound GPT parameter") end

local function batch_tensor(rows)
    local values = {}
    for _, row in ipairs(rows) do
        for _, value in ipairs(row) do values[#values + 1] = value end
    end
    return sm.indices(values, { #rows, #rows[1] }, { device = device })
end

local function close(label, actual, expected, absolute, relative)
    local delta = math.abs(actual - expected)
    assert(delta <= absolute + relative * math.abs(expected),
        ("%s %s: expected %.9g, got %.9g (error %.9g)"):format(device, label, expected, actual, delta))
    return delta
end

local logits = model(batch_tensor(tokens)):reshape({ #tokens * #tokens[1], vocabulary })
local loss = sm.nn.cross_entropy(logits, batch_tensor(labels):reshape({ #tokens * #tokens[1] }))
local expected_loss, expected_logits = evaluate(tokens, labels, weights, width, heads)
local actual_logits = reference.values(logits:to("cpu"))
assert(#actual_logits == #expected_logits, "wrong number of logits")
local logit_error = 0
for i, expected in ipairs(expected_logits) do
    logit_error = math.max(logit_error, close("logit " .. i, actual_logits[i], expected, 2e-6, 1e-5))
end
local actual_loss = loss:get()
local loss_error = close("loss", actual_loss, expected_loss, 2e-6, 1e-5)
loss:backward()

local settings = { lr = 0.003, eps = 1e-3, weight_decay = 0.01 }
local optimizer = sm.optim.AdamW(parameters, settings)
local gradient_error, count, step = 0, 0, 1e-5
for _, binding in ipairs(bindings) do
    local gradients = reference.values(assert(binding.parameter.grad, binding.name .. " gradient missing"):to("cpu"))
    local values, updated = binding.values, {}
    for i, value in ipairs(values) do
        values[i] = value + step
        local above = evaluate(tokens, labels, weights, width, heads)
        values[i] = value - step
        local below = evaluate(tokens, labels, weights, width, heads)
        values[i] = value
        local gradient = (above - below) / (2 * step)
        local label = binding.name .. " gradient " .. i
        gradient_error = math.max(gradient_error, close(label, gradients[i], gradient, 1e-6, 1e-5))
        -- On step one the bias corrections reduce the moments to g and g².
        updated[i] = value * (1 - settings.lr * settings.weight_decay)
            - settings.lr * gradient / (math.abs(gradient) + settings.eps)
        count = count + 1
    end
    binding.updated = updated
end

optimizer:step()
local update_error = 0
for _, binding in ipairs(bindings) do
    local actual = reference.values(binding.parameter:to("cpu"))
    for i, expected in ipairs(binding.updated) do
        update_error = math.max(update_error,
            close(binding.name .. " update " .. i, actual[i], expected, 3e-7, 1e-6))
    end
end
print(("PASS %s Tiny GPT Lua reference | %d parameters | loss %.8f | max errors logits %.3g loss %.3g gradients %.3g updates %.3g")
    :format(device, count, actual_loss, logit_error, loss_error, gradient_error, update_error))
