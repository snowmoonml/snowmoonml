local cuda = require("snowmoon.backend.cuda.cross_entropy")
local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

-- The CUDA backend fuses bounded rows and uses the composition beyond this width.
local max_fused_classes = 1024

registry.define{
    name = "cross_entropy_rows", arity = 2, internal = true,
    index_argument = 2, mask_argument = 2, save_inputs = { 1, 2 },
    shape = function(inputs) return { shape = { inputs[1].shape[1] } } end,
    forward = { cuda = cuda.forward },
    backward = function(gradient, node)
        local scores = tensor.state(node.arguments[1])
        local labels = tensor.state(node.arguments[2])
        local result = tensor.empty(scores.shape, "cuda", "float32")
        cuda.backward(tensor.state(result), node.plan, scores, labels, tensor.state(gradient))
        return result
    end,
}

return function(logits, targets)
    local scores = tensor.state(logits)
    local labels = tensor.state(targets)
    assert(scores and #scores.shape == 2 and scores.shape[1] > 0 and scores.shape[2] > 0,
        "cross_entropy expects non-empty [batch, classes] logits")
    local samples = scores.shape[1]
    assert(labels and #labels.shape == 1 and labels.shape[1] == samples,
        "cross_entropy expects one target per sample")
    assert(dtype.is_integer(labels.buffer.dtype), "cross_entropy expects int32 or int64 targets; use sm.indices")
    assert(labels.buffer.device == scores.buffer.device, "tensor devices must match")
    if scores.buffer.device == "cuda" and scores.buffer.dtype == "float32"
        and scores.shape[2] <= max_fused_classes
        and not capture.current() and layout.is_contiguous(scores) and layout.is_contiguous(labels) then
        return registry.call("cross_entropy_rows", logits, targets):sum() / samples
    end
    local shifted = logits - logits:max(2, true)
    local log_norm = shifted:exp():sum(2):log()
    local selected = registry.call("select_class", shifted, targets)
    return (log_norm - selected):sum() / samples
end
