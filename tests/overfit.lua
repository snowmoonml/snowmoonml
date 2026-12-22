-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local MLP = require("examples.mnist.mlp_model")
local TinyGPT = require("examples.tiny_gpt.tiny_gpt_model")

local batch_size, context, classes = 16, 8, 65

local function digit_batch(directory)
    if directory then
        local dataset = require("examples.mnist.mnist_data")(
            directory .. "/train-images-idx3-ubyte", directory .. "/train-labels-idx1-ubyte")
        return dataset:batches(batch_size, 9137)()
    end
    local images, targets = {}, {}
    for row = 1, batch_size do
        targets[row] = (row - 1) % 10 + 1
        for column = 1, 784 do
            images[#images + 1] = math.floor((column - 1) / 28) % 10 + 1 == targets[row] and 1 or 0
        end
    end
    return sm.tensor(images, { batch_size, 784 }), sm.indices(targets)
end

local function text_batch(path)
    if path then
        local dataset = require("examples.tiny_gpt.shakespeare_data")(path)
        assert(dataset.vocabulary == classes, "expected the pinned Tiny Shakespeare corpus")
        return dataset:batches("train", batch_size, context, 9137)()
    end
    local inputs, targets = {}, {}
    for row = 1, batch_size do
        for column = 1, context do
            local token = (row + column - 2) % 11 + 1
            inputs[#inputs + 1], targets[#targets + 1] = token, token % 11 + 1
        end
    end
    return sm.indices(inputs, { batch_size, context }), sm.indices(targets, { batch_size, context })
end

local function train(model, inputs, targets, class_count, rate)
    local optimizer = sm.optim.AdamW(model:parameters(), { lr = rate })
    local function loss()
        return sm.nn.cross_entropy(model(inputs):reshape({ targets:numel(), class_count }),
            targets:reshape({ targets:numel() }))
    end
    local history = {}
    for step = 1, 100 do
        optimizer:zero_grad()
        local objective = loss()
        history[step] = objective:get()
        assert(history[step] >= 0 and history[step] < math.huge, "non-finite loss at step " .. step)
        objective:backward()
        optimizer:step()
    end
    history[101] = sm.no_grad(loss):get()
    return history
end

local function verify(name, build, inputs, targets, class_count, rate, final_limit)
    local first = train(build(), inputs, targets, class_count, rate)
    local repeated = train(build(), inputs, targets, class_count, rate)
    for step, value in ipairs(first) do
        assert(value == repeated[step], name .. " changed under the same seed at step " .. step)
    end
    print(("%s | step 0 %.6f | step 100 %.6f | identical seeded losses"):format(name, first[1], first[101]))
    local initial_tolerance = class_count == 10 and 0.3 or 0.15
    assert(math.abs(first[1] - math.log(class_count)) < initial_tolerance, name .. " initial loss is far from ln(classes)")
    assert(first[101] >= 0 and first[101] < final_limit, name .. " failed to overfit its fixed batch")
end

local images, digits = digit_batch(arg[1])
verify("MNIST MLP", function() return MLP(784, 64, 10) end, images, digits, 10, 0.01, 0.02)
local inputs, tokens = text_batch(arg[2])
verify("Tiny GPT", function() return TinyGPT(classes, context, 32, 4, "cpu") end,
    inputs, tokens, classes, 0.01, 0.07)
