local random = require("snowmoon.core.random")
local tensor = require("snowmoon.core.tensor")
require("snowmoon")

return function(path)
    local file = assert(io.open(path, "rb"))
    local content, message = file:read("*a")
    file:close()
    assert(content, message)
    local boundary = math.floor(0.9 * #content)
    assert(boundary > 1 and #content - boundary > 1, "Tiny Shakespeare needs two non-empty splits")

    local seen, tokens = {}, {}
    for index = 1, boundary do
        seen[content:byte(index)] = true
    end
    local vocabulary = 0
    for byte = 0, 255 do
        if seen[byte] then
            tokens[byte] = vocabulary
            vocabulary = vocabulary + 1
        end
    end
    local encoded = content:gsub(".", function(character)
        local token = tokens[character:byte()]
        assert(token, "validation contains a byte absent from the training vocabulary")
        return string.char(token)
    end)

    local fingerprint
    local dataset = { vocabulary = vocabulary, training_bytes = boundary, validation_bytes = #encoded - boundary,
        tokenizer = "sorted-training-byte-v1", split = "floor-90-percent-v1" }
    function dataset:fingerprint()
        if fingerprint then return fingerprint end
        local a, b = 0, 0
        for i = 1, #content do
            local byte = content:byte(i)
            a = (a * 257 + byte) % 2147483647
            b = (b * 65599 + byte) % 2147483629
        end
        fingerprint = ("%d-%d-%d"):format(#content, a, b)
        return fingerprint
    end

    function dataset:bigram()
        local totals, transitions = {}, {}
        for token = 1, vocabulary do totals[token], transitions[token] = 0, {} end
        for index = 2, boundary do
            local previous, following = encoded:byte(index - 1, index)
            previous, following = previous + 1, following + 1
            local row = transitions[previous]
            totals[previous] = totals[previous] + 1
            row[following] = (row[following] or 0) + 1
        end
        return function(previous, following)
            local count = transitions[previous][following] or 0
            return math.log((totals[previous] + vocabulary) / (count + 1))
        end
    end

    function dataset:batches(split, batch_size, context, seed, device, skip)
        assert(split == "train" or split == "validation", "expected train or validation split")
        assert(type(batch_size) == "number" and batch_size >= 1 and batch_size % 1 == 0,
            "batch size must be a positive integer")
        assert(type(context) == "number" and context >= 1 and context % 1 == 0,
            "context must be a positive integer")
        local first = split == "train" and 1 or boundary + 1
        local last = (split == "train" and boundary or #encoded) - context
        assert(last >= first, "context must fit inside the selected split")
        local draw = random(seed)
        for _ = 1, (skip or 0) * batch_size do draw() end
        return function()
            local inputs, targets = {}, {}
            for row = 1, batch_size do
                local start = first + math.floor(draw() * (last - first + 1))
                for column = 1, context do
                    local at = (row - 1) * context + column
                    inputs[at] = encoded:byte(start + column - 1) + 1
                    targets[at] = encoded:byte(start + column) + 1
                end
            end
            local shape = { batch_size, context }
            return tensor.indices(inputs, shape, device, vocabulary), tensor.indices(targets, shape, device, vocabulary)
        end
    end
    return dataset
end
