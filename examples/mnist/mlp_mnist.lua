local sm = require("snowmoon")
local mnist = require("examples.mnist.mnist_data")

local directory = arg[1] or "build/mnist"
local epochs = tonumber(arg[2] or "3")
local optimizer_name = arg[3] or "sgd"
assert(epochs and epochs >= 1 and epochs % 1 == 0, "epochs must be a positive integer")
assert(optimizer_name == "sgd" or optimizer_name == "adamw", "optimizer must be sgd or adamw")

local function load(split)
    return mnist(directory .. "/" .. split .. "-images-idx3-ubyte",
        directory .. "/" .. split .. "-labels-idx1-ubyte")
end

local training, testing = load("train"), load("t10k")
local hidden_size, batch_size, classes = 64, 128, 10
local hidden = sm.nn.Linear(training.features, hidden_size, 1729)
local relu = sm.nn.ReLU()
local classifier = sm.nn.Linear(hidden_size, classes, 1730)
local model = sm.nn.Module(function(_, images)
    return classifier(relu(hidden(images)))
end, nil, { hidden, relu, classifier })
local parameters = model:parameters()
local optimizer = optimizer_name == "adamw" and sm.optim.AdamW(parameters, { lr = 0.001 })
    or sm.optim.SGD(parameters, { lr = 0.1 })

local function train_epoch(epoch)
    local total = 0
    for images, targets in training:batches(batch_size, 9137 + epoch) do
        optimizer:zero_grad()
        local loss = sm.nn.cross_entropy(model(images), targets)
        local value = loss:get()
        assert(value == value and value < math.huge, "MNIST training loss became non-finite")
        total = total + value * targets:numel()
        loss:backward()
        optimizer:step()
    end
    return total / training.size
end

local function evaluate()
    local correct, total = 0, 0
    for images, targets in testing:batches(batch_size) do
        local logits = model(images)
        total = total + sm.nn.cross_entropy(logits, targets):get() * targets:numel()
        for row = 1, targets:numel() do
            local winner, best = 1, logits:get(row, 1)
            for class = 2, classes do
                local score = logits:get(row, class)
                if score > best then
                    winner, best = class, score
                end
            end
            if winner == targets:get(row) then
                correct = correct + 1
            end
        end
    end
    return total / testing.size, correct
end

io.stdout:setvbuf("line")
print(("MNIST on CPU | %d → %d → %d | %s | %d train / %d test")
    :format(training.features, hidden_size, classes, optimizer_name, training.size, testing.size))
for epoch = 1, epochs do
    local start = os.clock()
    local loss = train_epoch(epoch)
    print(("Epoch %d/%d | train loss %.4f | %.1f CPU seconds"):format(epoch, epochs, loss, os.clock() - start))
end
local test_loss, correct = sm.no_grad(evaluate)
print(("Test loss %.4f | accuracy %.2f%% (%d/%d)")
    :format(test_loss, correct / testing.size * 100, correct, testing.size))
