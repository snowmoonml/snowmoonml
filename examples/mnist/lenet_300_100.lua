-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local mnist = require("examples.mnist.mnist_data")
local lenet = require("examples.mnist.lenet_300_100_model")

-- Frankle et al., ICML 2020, Table 1. Dense LeNet, with the OpenLTH MNIST transforms.
local directory = arg[1] or "build/mnist"
local updates = tonumber(arg[2] or "24000")
local seed = tonumber(arg[3] or "1729")
local device = arg[4] or "cpu"
local batch_size, learning_rate = 60, 0.0012
assert(updates and updates > 0 and updates % 1 == 0, "expected a positive update count")
assert(device == "cpu" or device == "cuda" or device == "metal" or device == "rocm", "expected cpu, cuda, metal, or rocm")

local function load(split)
    return mnist(directory .. "/" .. split .. "-images-idx3-ubyte",
        directory .. "/" .. split .. "-labels-idx1-ubyte")
end

local training, testing = load("train"), load("t10k")
assert(training.size == 60000 and testing.size == 10000, "expected the complete MNIST splits")

local model = lenet(seed, device)
local optimizer = sm.optim.AdamW(model:parameters(), { lr = learning_rate, weight_decay = 0 })

local function evaluate()
    local loss, correct, total = 0, 0, 0
    for images, labels in testing:batches(256) do
        local logits = model(images:to(device)):to("cpu")
        local size = labels:numel()
        loss = loss + sm.nn.cross_entropy(logits, labels):get() * size
        total = total + size
        local predictions = logits:argmax(2, false, "int32")
        for row = 1, size do
            if predictions:get(row) == labels:get(row) then correct = correct + 1 end
        end
    end
    assert(total == testing.size, "incomplete MNIST evaluation")
    print(("Test loss %.5f | accuracy %.2f%% (%d/%d)"):format(loss / total, 100 * correct / total, correct, total))
end

io.stdout:setvbuf("line")
print(("MNIST LeNet-300-100 | %s float32 | %d train / %d test | Adam lr %.4g | batch %d | %d updates | seed %d")
    :format(device, training.size, testing.size, learning_rate, batch_size, updates, seed))
local step, epoch, started = 0, 0, os.time()
while step < updates do
    epoch = epoch + 1
    local total, batches = 0, 0
    for images, labels in training:batches(batch_size, seed + epoch) do
        optimizer:zero_grad()
        local loss = sm.nn.cross_entropy(model(images:to(device)), labels:to(device))
        local value = loss:get()
        assert(value >= 0 and value < math.huge,
            ("invalid MNIST training loss at update %d: %s"):format(step + 1, tostring(value)))
        loss:backward()
        optimizer:step()
        total, batches, step = total + value, batches + 1, step + 1
        if step == updates then break end
    end
    print(("Update %d/%d | mean training loss %.5f | %ds elapsed")
        :format(step, updates, total / batches, os.time() - started))
end
sm.no_grad(evaluate)
