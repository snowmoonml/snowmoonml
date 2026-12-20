local capture = require("snowmoon.core.capture")
local tensor = require("snowmoon.core.tensor")
local memory = require("snowmoon.core.memory")
local precision = require("snowmoon.core.precision")
local replay = require("snowmoon.core.replay")
local cuda = require("snowmoon.backend.cuda.device")
local cuda_matmul = require("snowmoon.backend.cuda.matmul")
local registry = require("snowmoon.ops.registry")
local tape = require("snowmoon.autograd.tape")
local backward = require("snowmoon.autograd.backward")
local custom_gradient = require("snowmoon.autograd.custom_gradient").wrap
local register_op = require("snowmoon.autograd.custom_operator")
local grad = require("snowmoon.autograd.grad")
local remat = require("snowmoon.autograd.remat")
local remat_policy = require("snowmoon.autograd.remat_policy")
local Module = require("snowmoon.nn.module")
local Linear = require("snowmoon.nn.linear")
local Conv1d = require("snowmoon.nn.conv1d")
local Conv2d = require("snowmoon.nn.conv2d")
local pooling = require("snowmoon.nn.pool2d")
local resize2d = require("snowmoon.nn.resize2d")
local ReLU = require("snowmoon.nn.activation")
local Embedding = require("snowmoon.nn.embedding")
local LayerNorm = require("snowmoon.nn.layer_norm")
local BatchNorm = require("snowmoon.nn.batch_norm")
local group_norm = require("snowmoon.nn.group_norm")
local rms_norm = require("snowmoon.nn.rms_norm")
local Attention = require("snowmoon.nn.attention")
local scaled_dot_product_attention = require("snowmoon.nn.scaled_dot_product_attention").run
local rope = require("snowmoon.nn.rope")
local cross_entropy = require("snowmoon.ops.composites.cross_entropy")
local binary_cross_entropy_with_logits = require("snowmoon.nn.binary_cross_entropy")
local ctc_loss = require("snowmoon.ops.composites.ctc")
local ctc_decode = require("snowmoon.nn.ctc_decode")
local dropout = require("snowmoon.ops.composites.dropout")
local gelu = require("snowmoon.ops.composites.gelu")
local silu = require("snowmoon.ops.primitives.silu")
local gelu_linear = require("snowmoon.nn.gelu_linear")
local softmax = require("snowmoon.ops.composites.softmax")
local logsumexp = require("snowmoon.ops.composites.logsumexp").apply
local SGD = require("snowmoon.optim.sgd")
local AdamW = require("snowmoon.optim.adamw")
local grad_clip = require("snowmoon.optim.grad_clip")
local schedules = require("snowmoon.optim.schedules")
local classification_metrics = require("snowmoon.metrics.classification")
local batches = require("snowmoon.data.batches")
local wav = require("snowmoon.data.wav")
local log_mel = require("snowmoon.data.log_mel")
local word_errors = require("snowmoon.data.word_errors")
local compile = require("snowmoon.jit.compile")
local random = require("snowmoon.ops.random")

require("snowmoon.ops.primitives.elementwise")
require("snowmoon.ops.primitives.boolean")
require("snowmoon.ops.primitives.reductions")
require("snowmoon.ops.primitives.matmul")
require("snowmoon.ops.primitives.views")
local transfer = require("snowmoon.ops.primitives.transfer")
require("snowmoon.ops.primitives.cast")
local indexed = require("snowmoon.ops.primitives.indexed")
local nonzero = require("snowmoon.ops.primitives.nonzero")
local order = require("snowmoon.ops.primitives.order")
local joining = require("snowmoon.ops.primitives.concat")
require("snowmoon.ops.primitives.unfold1d")
require("snowmoon.ops.primitives.unfold2d")
require("snowmoon.ops.primitives.pool2d")

memory.register_cuda(cuda)
registry.observe(tape)
tensor.bind("copy_", registry.copy_into)
tensor.bind("gather", indexed.gather)
tensor.bind("take_along_axis", indexed.take_along_axis)
tensor.bind("scatter", indexed.scatter)
tensor.bind("scatter_add", indexed.scatter_add)
tensor.bind("logsumexp", logsumexp)
tensor.bind("topk", order.topk)
tensor.bind("sort", order.sort)
tensor.bind("argsort", order.argsort)
tensor.bind("nonzero", nonzero)
tensor.bind("set_", function(value, ...)
    tape.before_write(1, value)
    return tensor.set(value, ...)
end)
tensor.bind("backward", backward.apply)
tensor.bind("requires_grad", tape.requires_grad)
tensor.bind("requires_grad_", function(value, enabled)
    return tape.require_grad(value, enabled == nil or enabled)
end)
tensor.bind("zero_grad", function(value)
    replay.reject("clearing gradients")
    capture.require_eager("clearing gradients")
    rawset(value, "grad", nil)
    return value
end)

local function empty_cache()
    capture.require_eager("empty_cache")
    cuda.empty_cache()
end

local function set_memory_limit(bytes)
    capture.require_eager("setting the CUDA pool limit")
    return cuda.set_limit(bytes)
end

local function memory_snapshot()
    capture.require_eager("reading CUDA memory usage")
    return cuda.snapshot()
end

local function autocast(dtype, fn, ...)
    if dtype == "bfloat16" then
        assert(cuda_matmul.supports_fast_bfloat16(), "BF16 autocast requires CUDA compute capability 8.0 or newer")
    end
    return precision.scope("autocast", dtype, fn, ...)
end

local function construct(constructor, first, second, options)
    if type(options) ~= "table" or options.requires_grad == nil then
        return constructor(first, second, options)
    end
    local enabled = options.requires_grad
    assert(type(enabled) == "boolean", "requires_grad must be a boolean")
    local tensor_options = {}
    for name, option in pairs(options) do
        if name ~= "requires_grad" then
            tensor_options[name] = option
        end
    end
    return tape.require_grad(constructor(first, second, tensor_options), enabled)
end

local function full(shape, value, options)
    return construct(tensor.full, shape, value, options)
end

return registry.export({
    tensor = function(values, shape, options) return construct(tensor.new, values, shape, options) end,
    zeros = function(shape, options) return full(shape, 0, options) end,
    ones = function(shape, options) return full(shape, 1, options) end,
    full = full,
    arange = tensor.arange,
    logsumexp = logsumexp,
    clone = transfer.clone, to_table = transfer.to_table,
    indices = tensor.new_indices, gather = indexed.gather, take_along_axis = indexed.take_along_axis,
    topk = order.topk, sort = order.sort, argsort = order.argsort,
    nonzero = nonzero,
    scatter = indexed.scatter, scatter_add = indexed.scatter_add, concat = joining.concat, stack = joining.stack,
    rand = random.rand, randn = random.randn,
    random = { generator = random.generator, key = random.key, fold_in = random.fold_in },
    grad = grad, no_grad = tape.no_grad, custom_gradient = custom_gradient, register_op = register_op, jit = compile,
    matmul_precision = cuda_matmul.with_precision, autocast = autocast,
    remat = remat.wrap, remat_scope = remat_policy.scope,
    checkpoint = require("snowmoon.checkpoint.init"),
    nn = {
        Module = Module, Linear = Linear, Conv1d = Conv1d, Conv2d = Conv2d, ReLU = ReLU,
        MaxPool2d = pooling.MaxPool2d, AvgPool2d = pooling.AvgPool2d, resize2d = resize2d,
        cross_entropy = cross_entropy, binary_cross_entropy_with_logits = binary_cross_entropy_with_logits,
        dropout = dropout,
        Embedding = Embedding, LayerNorm = LayerNorm, BatchNorm = BatchNorm,
        GroupNorm = group_norm.GroupNorm, InstanceNorm = group_norm.InstanceNorm,
        group_norm = group_norm.group_norm, instance_norm = group_norm.instance_norm,
        Attention = Attention, gelu = gelu, gelu_linear = gelu_linear,
        RMSNorm = rms_norm.module, rms_norm = rms_norm.apply,
        silu = silu,
        scaled_dot_product_attention = scaled_dot_product_attention,
        rope = rope.apply, rope_tables = rope.tables,
        softmax = softmax.softmax, log_softmax = softmax.log_softmax,
        ctc_loss = ctc_loss, ctc_decode = ctc_decode,
    },
    optim = { SGD = SGD, AdamW = AdamW, schedules = schedules,
        clip_grad_norm_ = grad_clip.clip_grad_norm_, clip_by_global_norm = grad_clip.clip_by_global_norm },
    data = { batches = batches, wav = wav, log_mel = log_mel, word_errors = word_errors },
    metrics = { accuracy = classification_metrics.accuracy, iou = classification_metrics.iou },
    cuda = { is_available = cuda.is_available },
    memory = { stats = cuda.stats, scope = memory.scope, empty_cache = empty_cache,
        set_limit = set_memory_limit, snapshot = memory_snapshot },
})
