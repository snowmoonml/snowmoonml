-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local reference = require("tests.reference")
local TinyGPT = require("examples.tiny_gpt.tiny_gpt_model")
local settings = { lr = 0.003, eps = 1e-4, weight_decay = 0.01 }

local function step(device)
    local function tokens(values)
        return sm.indices(values, { 2, 4 }, { device = device })
    end
    local model = TinyGPT(11, 4, 8, 2, device)
    local parameters = model:parameters()
    -- A larger epsilon keeps roundoff in nearly zero gradients from dominating the update comparison.
    local optimizer = sm.optim.AdamW(parameters, settings)
    local inputs = tokens({ 1, 4, 8, 10, 2, 3, 5, 1 })
    local targets = tokens({ 4, 8, 10, 2, 3, 5, 1, 9 }):reshape({ 8 })
    local logits = model(inputs):reshape({ 8, 11 })
    local loss = sm.nn.cross_entropy(logits, targets)
    loss:backward()
    local gradients, initial = {}, {}
    for i, parameter in ipairs(parameters) do
        gradients[i] = parameter.grad:to("cpu")
        initial[i] = reference.values(parameter:to("cpu"))
    end
    optimizer:step()
    local updated = {}
    for i, parameter in ipairs(parameters) do updated[i] = parameter:to("cpu") end
    return logits:to("cpu"), loss:get(), gradients, updated, initial
end

local function close(label, observed, expected, absolute, relative)
    local delta = math.abs(observed - expected)
    assert(delta <= absolute + relative * math.abs(expected),
        ("%s: expected %.9g, got %.9g (error %.9g)"):format(label, expected, observed, delta))
    return delta
end

local function compare(label, actual, expected, absolute)
    local left, right = reference.values(actual), reference.values(expected)
    assert(#left == #right)
    local maximum = 0
    for i, value in ipairs(left) do
        maximum = math.max(maximum, close(label .. " element " .. i, value, right[i], absolute, 1e-5))
    end
    return maximum
end

local function verify_adamw(device, gradients, updated, initial)
    for i, gradient in ipairs(gradients) do
        local values, actual = reference.values(gradient), reference.values(updated[i])
        for j, g in ipairs(values) do
            local before = initial[i][j]
            local expected = before - settings.lr * (g / (math.abs(g) + settings.eps)
                + settings.weight_decay * before)
            close(device .. " AdamW scalar reference", actual[j], expected, 2e-7, 1e-6)
        end
    end
end

local cpu_logits, cpu_loss, cpu_grad, cpu_weights, cpu_initial = step("cpu")
local cuda_logits, cuda_loss, cuda_grad, cuda_weights, cuda_initial = step("cuda")
verify_adamw("cpu", cpu_grad, cpu_weights, cpu_initial)
verify_adamw("cuda", cuda_grad, cuda_weights, cuda_initial)
local loss_error = close("loss", cuda_loss, cpu_loss, 2e-6, 1e-5)
local logit_error = compare("logits", cuda_logits, cpu_logits, 3e-6)
local gradient_error, weight_error = 0, 0
for i, gradient in ipairs(cuda_grad) do
    gradient_error = math.max(gradient_error, compare("gradient " .. i, gradient, cpu_grad[i], 3e-6))
    weight_error = math.max(weight_error, compare("AdamW parameter " .. i, cuda_weights[i], cpu_weights[i], 3e-6))
end
print(("PASS Tiny GPT CPU/CUDA training step | max deltas logits %.3g loss %.3g gradients %.3g weights %.3g")
    :format(logit_error, loss_error, gradient_error, weight_error))
