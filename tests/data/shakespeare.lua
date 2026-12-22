-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local shakespeare = require("examples.tiny_gpt.shakespeare_data")
local check = require("tests.check")

local path = os.tmpname()
local function test()
    local file = assert(io.open(path, "wb"))
    assert(file:write(string.rep("ab", 45), string.rep("c", 10)))
    assert(file:close())
    check.fails("absent from the training vocabulary", function() shakespeare(path) end)
    file = assert(io.open(path, "wb"))
    assert(file:write(string.rep("abc", 30), string.rep("a", 10)))
    assert(file:close())
    local data = shakespeare(path)
    assert(data.vocabulary == 3 and data.training_bytes == 90 and data.validation_bytes == 10)
    local train = data:batches("train", 2, 4, 9137)
    local repeated = data:batches("train", 2, 4, 9137)
    local x, y = train()
    local same_x, same_y = repeated()
    for row = 1, 2 do
        for position = 1, 4 do
            assert(x:get(row, position) == same_x:get(row, position))
            assert(y:get(row, position) == same_y:get(row, position))
            assert(y:get(row, position) == x:get(row, position) % 3 + 1)
        end
    end
    local validation = data:batches("validation", 1, 9, 1741)
    local inputs, targets = validation()
    local ones = { 1, 1, 1, 1, 1, 1, 1, 1, 1 }
    check.tensor(inputs, { 1, 9 }, ones)
    check.tensor(targets, { 1, 9 }, ones)
    local bigram = data:bigram()
    assert(math.abs(bigram(1, 2) - math.log(33 / 31)) < 1e-12)
    assert(math.abs(bigram(1, 1) - math.log(33)) < 1e-12)
    check.fails("fit inside", function() data:batches("validation", 1, 10, 1741) end)
end

local ok, message = pcall(test)
os.remove(path)
assert(ok, message)
