-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local identify = require("examples.data_fingerprint")
local sm = require("snowmoon")

local side = 28
local features = side * side

local function read(path)
    local file = assert(io.open(path, "rb"))
    local bytes, message = file:read("*a")
    file:close()
    return assert(bytes, message)
end

local function uint32(bytes, position)
    local a, b, c, d = bytes:byte(position, position + 3)
    assert(d, "truncated IDX header")
    return ((a * 256 + b) * 256 + c) * 256 + d
end

return function(images_path, labels_path)
    local images, labels = read(images_path), read(labels_path)
    assert(uint32(images, 1) == 2051, "expected MNIST IDX images")
    assert(uint32(labels, 1) == 2049, "expected MNIST IDX labels")
    local count = uint32(images, 5)
    assert(count > 0 and count == uint32(labels, 5), "MNIST image and label counts must match and be positive")
    assert(uint32(images, 9) == side and uint32(images, 13) == side, "MNIST images must be 28 by 28")
    assert(#images == 16 + count * features and #labels == 8 + count, "MNIST payload size does not match its IDX header")
    for index = 1, count do
        assert(labels:byte(8 + index) <= 9, "MNIST label must be a digit from 0 to 9")
    end

    local dataset = { size = count, features = features }
    local fingerprint
    function dataset:fingerprint()
        fingerprint = fingerprint or ("mnist-idx-v1:%s:%s"):format(identify(images), identify(labels))
        return fingerprint
    end

    function dataset:get_batch(indices)
        local size = #indices
        local inputs, targets = {}, {}
        for row = 1, size do
            local sample = indices[row]
            assert(type(sample) == "number" and sample >= 1 and sample <= count and sample % 1 == 0,
                "MNIST sample index is out of range")
            local start = 16 + (sample - 1) * features
            local offset = (row - 1) * features
            for pixel = 1, features do
                inputs[offset + pixel] = images:byte(start + pixel) / 255
            end
            targets[row] = labels:byte(8 + sample) + 1
        end
        return sm.tensor(inputs, { size, features }), sm.indices(targets)
    end

    function dataset:batches(batch_size, seed)
        return sm.data.batches(self, { batch_size = batch_size, seed = seed })
    end
    return dataset
end
