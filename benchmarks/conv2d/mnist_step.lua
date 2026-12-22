-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local tensor = require("snowmoon.core.tensor")
local with_file = require("snowmoon.core.checkpoint_file").with_file

local mode, fixture_path, result, device = arg[1], arg[2], arg[3], arg[4] or "cpu"
assert(fixture_path and result and (device == "cpu" or device == "cuda"), "expected fixture, output and device")
assert(ffi.abi("le"), "expected a little-endian host")
local batch, side, channels, classes = 8, 28, 4, 10
local split, total = 3, 6
assert(arg[5] == nil or arg[5] == "pool" or arg[5] == "depthwise" or arg[5] == "depthwise-direct",
    "expected optional pool, depthwise, or depthwise-direct mode")
local pooled = arg[5] == "pool"
local grouped = arg[5] == "depthwise" or arg[5] == "depthwise-direct"
local depth_channels = arg[5] == "depthwise" and 2 * channels or channels
local output_side = pooled and 4 or 14
local features = output_side * output_side * channels
local recipe = "mnist-" .. (arg[5] or "conv2d") .. "-v1"
local convolution = sm.nn.Conv2d(1, channels, { 3, 5 }, { stride = 2, padding = { 1, 2 }, seed = 19, device = device })
local classifier = sm.nn.Linear(features, classes, 23, device)
local relu = sm.nn.ReLU()
local max_pool = pooled and sm.nn.MaxPool2d(3, { stride = 2, padding = 1 })
local avg_pool = pooled and sm.nn.AvgPool2d(3, { stride = 2, padding = 1, count_include_pad = false })
local depthwise = grouped and sm.nn.Conv2d(channels, depth_channels, 3, { groups = channels, padding = 1, seed = 29, device = device })
local pointwise = grouped and sm.nn.Conv2d(depth_channels, channels, 1, { seed = 31, device = device })
local layers = grouped and { convolution, depthwise, pointwise, classifier } or { convolution, classifier }
local model = sm.nn.Module(function(_, input)
    local activations = relu(convolution(input))
    if pooled then activations = avg_pool(max_pool(activations)) end
    if grouped then activations = relu(pointwise(relu(depthwise(activations)))) end
    return classifier(activations:reshape({ batch, features }))
end, nil, layers)
local parameters = model:parameters()
local optimizer = sm.optim.AdamW(parameters, { lr = 0.001, eps = 1e-4 })

local function write(file, value)
    local host = sm.no_grad(value.to, value, "cpu")
    assert(file:write(ffi.string(tensor.state(host).buffer.data, host:numel() * 4)))
end

local function read(file, shape)
    local value = tensor.empty(shape, "cpu", "float32")
    local size = value:numel() * 4
    local bytes = file:read(size)
    assert(bytes and #bytes == size, "truncated CNN fixture")
    ffi.copy(tensor.state(value).buffer.data, bytes, size)
    return value
end

local function label_values(value)
    local values = {}
    for index = 1, value:numel() do values[index] = value:get(index) end
    return values
end

if mode == "capture" then
    assert(device == "cpu", "capture requires CPU")
    local mnist = require("examples.mnist.mnist_data")
    local data = mnist(result .. "/train-images-idx3-ubyte", result .. "/train-labels-idx1-ubyte")
    local next_batch = data:batches(batch, 41)
    with_file(fixture_path, "wb", function(file)
        for _, parameter in ipairs(parameters) do write(file, parameter) end
        for _ = 1, total do
            local inputs, labels = next_batch()
            write(file, inputs)
            write(file, sm.tensor(label_values(labels)))
        end
    end)
    print("Captured six batches of real MNIST images and the CNN's initial weights")
    return
end

local function step(file)
    local input = read(file, { batch, side, side, 1 }):to(device):requires_grad_()
    local labels = sm.indices(label_values(read(file, { batch })), nil, { device = device })
    optimizer:zero_grad()
    local logits = model(input)
    local loss = sm.nn.cross_entropy(logits, labels)
    local value = loss:get()
    assert(value >= 0 and value < math.huge, "non-finite CNN loss")
    loss:backward()
    optimizer:step()
    return value, logits, input.grad
end

with_file(fixture_path, "rb", function(file)
    sm.no_grad(function()
        for _, parameter in ipairs(parameters) do parameter:copy_(read(file, parameter:shape())) end
    end)

    if mode == "verify" then
        local loss, logits, input_gradient = step(file)
        with_file(result, "rb", function(reference)
            local loss_error = math.abs(loss - read(reference, {}):get())
            assert(loss_error <= 2e-6, "CNN loss mismatch")
            local function compare(label, value, tolerance)
                local expected = read(reference, value:shape())
                local largest = (value:to("cpu") - expected):abs():max():get()
                assert(largest <= tolerance, ("%s error %.9g exceeds %.9g"):format(label, largest, tolerance))
                return largest
            end
            local logits_error, input_error = compare("logits", logits, 2e-5), compare("input gradient", input_gradient, 2e-6)
            local gradients, weights = 0, 0
            for i, parameter in ipairs(parameters) do
                gradients = math.max(gradients, compare("gradient " .. i, parameter.grad, 2e-6))
                weights = math.max(weights, compare("parameter " .. i, parameter, 2e-6))
            end
            assert(reference:read(1) == nil, "unexpected trailing CNN reference data")
            print(("PASS %s CNN LibTorch parity | loss %.8g | logits %.8g | input gradient %.8g"
                .. " | parameter gradients %.8g | updated weights %.8g")
                :format(device, loss_error, logits_error, input_error, gradients, weights))
        end)
        return
    end

    assert(mode == "full" or mode == "first" or mode == "resumed", "expected full, first, or resumed")
    local update = 0
    local progress = {}
    function progress:state_dict() return { update = update, recipe = recipe } end
    function progress:prepare_load_state_dict(saved)
        assert(saved.recipe == recipe and saved.update == split, "incompatible CNN checkpoint")
        return function() update = saved.update end
    end
    local bindings = { optimizer = optimizer, progress = progress }
    for i, parameter in ipairs(parameters) do bindings["weight." .. i] = parameter end
    if mode == "resumed" then
        sm.checkpoint.load(result .. "/first.chk", bindings)
        assert(file:seek("cur", update * batch * (side * side + 1) * 4))
        sm.checkpoint.save(result .. "/loaded.chk", bindings)
    end
    local final = mode == "first" and split or total
    for next_update = update + 1, final do
        local loss = step(file)
        update = next_update
        if update > split then print(("%d %a"):format(update, loss)) end
    end
    sm.checkpoint.save(result .. "/" .. mode .. ".chk", bindings)
end)
