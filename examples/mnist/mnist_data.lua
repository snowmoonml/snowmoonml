local random = require("snowmoon.core.random")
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

local function order(size, seed)
    if seed == nil then
        return nil
    end
    local draw = random(seed)
    local indices = {}
    for position = 1, size do
        indices[position] = position
    end
    for position = size, 2, -1 do
        local other = math.floor(draw() * position) + 1
        indices[position], indices[other] = indices[other], indices[position]
    end
    return indices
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
    function dataset:batches(batch_size, seed)
        assert(type(batch_size) == "number" and batch_size >= 1 and batch_size % 1 == 0,
            "batch size must be a positive integer")
        local indices = order(count, seed)
        local cursor = 1
        return function()
            if cursor > count then
                return nil
            end
            local size = math.min(batch_size, count - cursor + 1)
            local inputs, targets = {}, {}
            for row = 1, size do
                local position = cursor + row - 1
                local sample = indices and indices[position] or position
                local start = 16 + (sample - 1) * features
                local offset = (row - 1) * features
                for pixel = 1, features do
                    inputs[offset + pixel] = images:byte(start + pixel) / 255
                end
                targets[row] = labels:byte(8 + sample) + 1
            end
            cursor = cursor + size
            return sm.tensor(inputs, { size, features }), sm.indices(targets)
        end
    end
    return dataset
end
