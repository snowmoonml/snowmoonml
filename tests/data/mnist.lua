-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local mnist = require("examples.mnist.mnist_data")
local check = require("tests.check")

local image_path, label_path = os.tmpname(), os.tmpname()
local function write(path, content)
    local file = assert(io.open(path, "wb"))
    assert(file:write(content))
    assert(file:close())
end

local function test()
    local image_header = string.char(0, 0, 8, 3, 0, 0, 0, 3, 0, 0, 0, 28, 0, 0, 0, 28)
    local label_header = string.char(0, 0, 8, 1, 0, 0, 0, 3)
    write(image_path, image_header .. string.rep(string.char(0), 784)
        .. string.rep(string.char(128), 784) .. string.rep(string.char(255), 784))
    write(label_path, label_header .. string.char(0, 3, 9))
    local dataset = mnist(image_path, label_path)
    assert(dataset.size == 3 and dataset.features == 784)
    local next_batch = dataset:batches(2)
    local images, labels = next_batch()
    check.tensor(labels, { 2 }, { 1, 4 })
    assert(images:numel() == 2 * 784 and images:get(1, 784) == 0)
    assert(math.abs(images:get(2, 1) - 128 / 255) < 1e-6)
    images, labels = next_batch()
    check.tensor(labels, { 1 }, { 10 })
    assert(images:get(1, 784) == 1 and next_batch() == nil)

    local first, second = dataset:batches(1, 1730), dataset:batches(1, 1730)
    local seen = {}
    for _ = 1, 3 do
        local a, x = first()
        local b, y = second()
        local label = tonumber(x:get(1))
        assert(label == y:get(1) and a:get(1, 1) == b:get(1, 1) and not seen[label])
        seen[label] = true
    end
    assert(seen[1] and seen[4] and seen[10])

    local identity = dataset:fingerprint()
    write(label_path, label_header .. string.char(0, 4, 9))
    assert(mnist(image_path, label_path):fingerprint() ~= identity)
    check.fails("MNIST sample index is out of range", function() dataset:get_batch({ 4 }) end)
    write(label_path, label_header .. string.char(0, 3, 10))
    check.fails("label must be a digit", function() mnist(image_path, label_path) end)
    write(label_path, label_header)
    check.fails("payload size", function() mnist(image_path, label_path) end)
    write(image_path, image_header:sub(1, 3))
    check.fails("truncated IDX", function() mnist(image_path, label_path) end)
end

local ok, message = pcall(test)
os.remove(image_path)
os.remove(label_path)
assert(ok, message)
