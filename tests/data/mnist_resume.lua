-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local mnist = require("examples.mnist.mnist_data")

local mode, device, scratch, directory = unpack(arg)
local function write(path, content)
    local file = assert(io.open(path, "wb"))
    assert(file:write(content))
    assert(file:close())
end

if mode == "fixture" then
    local images = { string.char(0, 0, 8, 3, 0, 0, 0, 19, 0, 0, 0, 28, 0, 0, 0, 28) }
    local labels = { string.char(0, 0, 8, 1, 0, 0, 0, 19) }
    for index = 1, 19 do
        images[#images + 1] = string.rep(string.char(index * 13), 784)
        labels[#labels + 1] = string.char(index % 10)
    end
    write(directory .. "/train-images-idx3-ubyte", table.concat(images))
    write(directory .. "/train-labels-idx1-ubyte", table.concat(labels))
    return
end

local data = mnist(directory .. "/train-images-idx3-ubyte", directory .. "/train-labels-idx1-ubyte")
local batch_size = data.size == 19 and 4 or 128
local reads, total = 0, data.size
local loader = sm.data.batches({
    size = total,
    fingerprint = function() return data:fingerprint() end,
    get_batch = function(_, indices)
        reads = reads + 1
        local images, targets = data:get_batch(indices)
        return images:to(device), targets:to(device), indices
    end,
}, { batch_size = batch_size, seed = 9138 })
local model = sm.nn.Linear(784, 10, 1729, device)
local optimizer = sm.optim.SGD(model:parameters(), { lr = 0.01 })
local components = { model = model, optimizer = optimizer, data = loader }
local split = math.floor(math.ceil(total / batch_size) / 2)
if mode == "resume" then
    sm.checkpoint.load(scratch .. "/first.chk", components)
    assert(reads == 0 and loader:state_dict().position == split * batch_size,
        "restore fetched earlier samples or lost the batch position")
end

local last_size
for images, targets, indices in loader do
    optimizer:zero_grad()
    local loss = sm.nn.cross_entropy(model(images), targets)
    local value = loss:get()
    assert(value >= 0 and value < math.huge, "non-finite loss")
    loss:backward()
    optimizer:step()
    local labels = targets:to("cpu"):to_table()
    for i, label in ipairs(labels) do labels[i] = tonumber(label) end
    print(table.concat(indices, ","), table.concat(labels, ","), ("%a"):format(value))
    last_size = #indices
    if mode == "first" and reads == split then break end
end
local saved_position = loader:state_dict().position
if mode == "first" then
    assert(saved_position == split * batch_size)
else
    local remainder = total % batch_size
    assert(saved_position == total and last_size == (remainder == 0 and batch_size or remainder))
end
sm.checkpoint.save(scratch .. "/" .. mode .. ".chk", components)
