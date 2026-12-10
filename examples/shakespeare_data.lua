local random = require("snowmoon.core.random")
local sm = require("snowmoon")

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

    local dataset = { vocabulary = vocabulary, training_bytes = boundary, validation_bytes = #encoded - boundary }
    function dataset:batches(split, batch_size, context, seed, device)
        assert(split == "train" or split == "validation", "expected train or validation split")
        assert(type(batch_size) == "number" and batch_size >= 1 and batch_size % 1 == 0,
            "batch size must be a positive integer")
        assert(type(context) == "number" and context >= 1 and context % 1 == 0,
            "context must be a positive integer")
        local first = split == "train" and 1 or boundary + 1
        local last = (split == "train" and boundary or #encoded) - context
        assert(last >= first, "context must fit inside the selected split")
        local draw = random(seed)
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
            return sm.tensor(inputs, shape, { device = device }), sm.tensor(targets, shape, { device = device })
        end
    end
    return dataset
end
