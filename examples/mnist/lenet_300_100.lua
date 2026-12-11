local sm = require("snowmoon")
local mnist = require("examples.mnist.mnist_data")
local random = require("snowmoon.core.random")

-- Frankle et al., ICML 2020, Table 1. Dense LeNet, with the OpenLTH MNIST transforms.
local directory = arg[1] or "build/mnist"
local updates = tonumber(arg[2] or "24000")
local seed = tonumber(arg[3] or "1729")
local device = arg[4] or "cpu"
local batch_size, learning_rate = 60, 0.0012
assert(updates and updates > 0 and updates % 1 == 0, "expected a positive update count")
assert(device == "cpu" or device == "cuda", "expected cpu or cuda")
local draw = random(seed)

local function load(split)
    return mnist(directory .. "/" .. split .. "-images-idx3-ubyte",
        directory .. "/" .. split .. "-labels-idx1-ubyte")
end

local training, testing = load("train"), load("t10k")
assert(training.size == 60000 and testing.size == 10000, "expected the complete MNIST splits")

local function linear(inputs, outputs)
    local layer = sm.nn.Linear(inputs, outputs, seed, device)
    local weights, biases = {}, {}
    local scale = math.sqrt(2 / inputs)
    for index = 1, inputs * outputs, 2 do
        local magnitude, angle = scale * math.sqrt(-2 * math.log(draw())), 2 * math.pi * draw()
        weights[index] = magnitude * math.cos(angle)
        if index < inputs * outputs then weights[index + 1] = magnitude * math.sin(angle) end
    end
    for index = 1, outputs do biases[index] = (2 * draw() - 1) / math.sqrt(inputs) end
    sm.no_grad(function()
        layer.weight:copy_(sm.tensor(weights, { outputs, inputs }, { device = device }))
        layer.bias:copy_(sm.tensor(biases, nil, { device = device }))
    end)
    return layer
end

local hidden1, hidden2, classifier = linear(784, 300), linear(300, 100), linear(100, 10)
local relu = sm.nn.ReLU()
local function forward(self, images)
    local normalized = (images - 0.1307) / 0.3081
    return self.classifier(relu(self.hidden2(relu(self.hidden1(normalized)))))
end
local model = sm.nn.Module(forward, nil, { hidden1, hidden2, classifier })
model.hidden1, model.hidden2, model.classifier = hidden1, hidden2, classifier
local optimizer = sm.optim.AdamW(model:parameters(), { lr = learning_rate, weight_decay = 0 })

local function evaluate()
    local loss, correct, total = 0, 0, 0
    for images, labels in testing:batches(256) do
        local logits = model(images:to(device)):to("cpu")
        local size = labels:numel()
        loss = loss + sm.nn.cross_entropy(logits, labels):get() * size
        total = total + size
        for row = 1, size do
            local best = 1
            for class = 2, 10 do
                if logits:get(row, class) > logits:get(row, best) then best = class end
            end
            if best == labels:get(row) then correct = correct + 1 end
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
        assert(value >= 0 and value < math.huge, "non-finite MNIST training loss")
        loss:backward()
        optimizer:step()
        total, batches, step = total + value, batches + 1, step + 1
        if step == updates then break end
    end
    print(("Update %d/%d | mean training loss %.5f | %ds elapsed")
        :format(step, updates, total / batches, os.time() - started))
end
sm.no_grad(evaluate)
