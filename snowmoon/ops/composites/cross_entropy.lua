local op = require("snowmoon.ops.registry").call
local tensor = require("snowmoon.core.tensor")

return function(logits, targets)
    local scores = tensor.state(logits)
    local labels = tensor.state(targets)
    assert(scores and #scores.shape == 2 and scores.shape[1] > 0 and scores.shape[2] > 0,
        "cross_entropy expects non-empty [batch, classes] logits")
    local samples = scores.shape[1]
    assert(labels and #labels.shape == 1 and labels.shape[1] == samples,
        "cross_entropy expects one target per sample")
    assert(labels.buffer.device == scores.buffer.device, "tensor devices must match")
    local shifted = logits - logits:max(2, true)
    local log_norm = shifted:exp():sum(2):log()
    local selected = op("select_class", shifted, targets)
    return (log_norm - selected):sum() / samples
end
