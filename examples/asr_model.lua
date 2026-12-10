local sm = require("snowmoon")

return function(bands, classes, device)
    local width = 64
    local stem = sm.nn.Conv1d(bands, width, 25, { stride = 2, padding = 12, seed = 109, device = device })
    local first = sm.nn.Linear(width, width, 113, device)
    local second = sm.nn.Linear(width, width, 127, device)
    local classifier = sm.nn.Linear(width, classes, 137, device)
    local relu = sm.nn.ReLU()
    return sm.nn.Module(function(_, inputs, lengths)
        local activation = stem(inputs)
        local batch, time = unpack(activation:shape())
        local hidden = relu(activation:reshape({ batch * time, width }))
        hidden = relu(first(hidden) + hidden)
        local logits = classifier(relu(second(hidden) + hidden))
        local output_lengths = {}
        for row = 1, batch do output_lengths[row] = math.ceil(lengths[row] / 2) end
        return logits:reshape({ batch, time, classes }), output_lengths
    end, nil, { stem, first, second, classifier })
end
