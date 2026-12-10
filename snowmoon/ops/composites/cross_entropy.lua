local op = require("snowmoon.ops.registry").call
local one_hot = require("snowmoon.ops.composites.one_hot")
local tensor = require("snowmoon.core.tensor")

return function(logits, targets)
    local scores = tensor.state(logits)
    local labels = tensor.state(targets)
    assert(scores and #scores.shape == 2 and scores.shape[1] > 0 and scores.shape[2] > 0,
        "cross_entropy expects non-empty [batch, classes] logits")
    local samples, classes = scores.shape[1], scores.shape[2]
    assert(labels and #labels.shape == 1 and labels.shape[1] == samples,
        "cross_entropy expects one target per sample")
    assert(labels.buffer.device == scores.buffer.device, "tensor devices must match")
    local mask = one_hot(targets, classes, "cross_entropy target")
    local shifted = logits - logits:max(2, true)
    local log_norm = shifted:exp():sum(2):log()
    local selected = op("where", mask, shifted, 0):sum(2)
    return (log_norm - selected):sum() / samples
end
