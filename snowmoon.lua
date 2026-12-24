-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local tensor = require("snowmoon.core.tensor")
local memory = require("snowmoon.core.memory")
local precision = require("snowmoon.core.precision")
local replay = require("snowmoon.core.replay")
local cuda = require("snowmoon.backend.cuda.device")
local metal = require("snowmoon.backend.metal.device")
local rocm = require("snowmoon.backend.rocm.device")
local streams = require("snowmoon.backend.cuda.stream")
local cuda_matmul = require("snowmoon.backend.cuda.matmul")
local registry = require("snowmoon.ops.registry")
local tape = require("snowmoon.autograd.tape")
local backward = require("snowmoon.autograd.backward")
local custom_gradient = require("snowmoon.autograd.custom_gradient").wrap
local register_op = require("snowmoon.autograd.custom_operator").register
local functional = require("snowmoon.autograd.grad")
local forward = require("snowmoon.autograd.forward")
local remat = require("snowmoon.autograd.remat")
local remat_policy = require("snowmoon.autograd.remat_policy")
local Module = require("snowmoon.nn.module")
local Linear = require("snowmoon.nn.linear").new
local lora = require("snowmoon.nn.lora")
local recurrent = require("snowmoon.nn.recurrent")
local Conv1d = require("snowmoon.nn.conv1d")
local Conv2d = require("snowmoon.nn.conv2d")
local Conv3d = require("snowmoon.nn.conv3d")
local conv_transpose = require("snowmoon.nn.conv_transpose")
local pooling = require("snowmoon.nn.pool2d")
local volume_pooling = require("snowmoon.nn.pool3d")
local resize2d = require("snowmoon.nn.resize2d")
local activation = require("snowmoon.nn.activation")
local container = require("snowmoon.nn.container")
local embedding = require("snowmoon.nn.embedding")
local LayerNorm = require("snowmoon.nn.layer_norm")
local BatchNorm = require("snowmoon.nn.batch_norm")
local group_norm = require("snowmoon.nn.group_norm")
local rms_norm = require("snowmoon.nn.rms_norm")
local Attention = require("snowmoon.nn.attention")
local scaled_dot_product_attention = require("snowmoon.nn.scaled_dot_product_attention").run
local rope = require("snowmoon.nn.rope")
local cross_entropy = require("snowmoon.ops.composites.cross_entropy")
local binary_cross_entropy_with_logits = require("snowmoon.nn.binary_cross_entropy")
local regression_loss = require("snowmoon.nn.regression_loss")
local kl_div = require("snowmoon.nn.kl_div")
local criteria = require("snowmoon.nn.criterion")
local pad = require("snowmoon.ops.primitives.pad")
local splitting = require("snowmoon.ops.primitives.split")
local ctc_loss = require("snowmoon.ops.composites.ctc")
local ctc_decode = require("snowmoon.nn.ctc_decode")
local dropout = require("snowmoon.ops.composites.dropout")
local Dropout = require("snowmoon.nn.dropout")
local gelu = require("snowmoon.ops.composites.gelu")
local silu = require("snowmoon.ops.primitives.silu")
local activations = require("snowmoon.ops.composites.activations")
local comparisons = require("snowmoon.ops.composites.comparisons")
local transforms = require("snowmoon.ops.composites.transforms")
local shape_ops = require("snowmoon.ops.composites.shape")
local activation_linear = require("snowmoon.nn.activation_linear")
local softmax = require("snowmoon.ops.composites.softmax")
local logsumexp = require("snowmoon.ops.composites.logsumexp").apply
local SGD = require("snowmoon.optim.sgd")
local Adam = require("snowmoon.optim.adam")
local AdamW = require("snowmoon.optim.adamw")
local grad_clip = require("snowmoon.optim.grad_clip")
local accumulate_gradients = require("snowmoon.optim.accumulate")
local schedules = require("snowmoon.optim.schedules")
local classification_metrics = require("snowmoon.metrics.classification")
local confusion_metrics = require("snowmoon.metrics.confusion")
local ranking_metrics = require("snowmoon.metrics.ranking")
local report_metrics = require("snowmoon.metrics.report")
local multilabel_metrics = require("snowmoon.metrics.multilabel")
local standard_metrics = require("snowmoon.metrics.standard")
local text_metrics = require("snowmoon.metrics.text")
local tokenizer = require("snowmoon.data.tokenizer")
local generation = require("snowmoon.generation.init")
local einsum = require("snowmoon.ops.composites.einsum")
local linalg_ops = require("snowmoon.ops.composites.linalg")
local transformer = require("snowmoon.nn.transformer")
local batches = require("snowmoon.data.batches")
local wav = require("snowmoon.data.wav")
local log_mel = require("snowmoon.data.log_mel")
local word_errors = require("snowmoon.data.word_errors")
local compile = require("snowmoon.jit.compile")
local random = require("snowmoon.ops.random")
local dlpack = require("snowmoon.interop.dlpack")

require("snowmoon.ops.primitives.elementwise")
require("snowmoon.ops.primitives.boolean")
local cumsum = require("snowmoon.ops.primitives.reductions")
require("snowmoon.ops.primitives.matmul")
require("snowmoon.ops.primitives.views")
local transfer = require("snowmoon.ops.primitives.transfer")
require("snowmoon.ops.primitives.cast")
local indexed = require("snowmoon.ops.primitives.indexed")
local movement = require("snowmoon.ops.composites.movement")
local nonzero = require("snowmoon.ops.primitives.nonzero")
local order = require("snowmoon.ops.primitives.order")
local joining = require("snowmoon.ops.primitives.concat")
require("snowmoon.ops.primitives.unfold1d")
require("snowmoon.ops.primitives.unfold2d")
require("snowmoon.ops.primitives.pool2d")
require("snowmoon.ops.primitives.volume")

memory.register("cuda", {
    allocate = function(bytes, format) return cuda.allocate(bytes, format.pointer) end,
    copy = function(destination, source, bytes, destination_device, source_device)
        return cuda.copy(destination, destination_device, source, source_device, bytes)
    end,
    zero = cuda.zero,
})
memory.register("metal", metal)
memory.register("rocm", rocm)
registry.observe(tape)
registry.observe_forward(forward)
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
tensor.bind("pad", pad)
tensor.bind("split", splitting.split)
tensor.bind("chunk", splitting.chunk)
tensor.bind("cumsum", cumsum)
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
tensor.bind("item", function(value)
    local state = assert(tensor.state(value), "item expects a tensor")
    assert(state.count == 1, "item expects a tensor with one element")
    if #state.shape == 0 then return value:get() end
    local indices = {}
    for axis = 1, #state.shape do indices[axis] = 1 end
    return value:get(unpack(indices))
end)
tensor.bind("clamp", transforms.clamp)
tensor.bind("clip", transforms.clip)
tensor.bind("square", transforms.square)
tensor.bind("rsqrt", transforms.rsqrt)
tensor.bind("gt", comparisons.gt)
tensor.bind("ge", comparisons.ge)
tensor.bind("ne", comparisons.ne)
tensor.bind("flatten", shape_ops.flatten)
tensor.bind("roll", movement.roll)
tensor.bind("flip", movement.flip)
tensor.bind("index_select", movement.index_select)
tensor.bind("repeat_interleave", movement.repeat_interleave)
tensor.bind("tril", movement.tril)
tensor.bind("triu", movement.triu)
tensor.bind("masked_select", movement.masked_select)
tensor.bind("searchsorted", movement.searchsorted)
tensor.bind("one_hot", movement.one_hot)
tensor.bind("bincount", movement.bincount)
tensor.bind("relu", activations.relu)
tensor.bind("leaky_relu", activations.leaky_relu)
tensor.bind("elu", activations.elu)
tensor.bind("selu", activations.selu)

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
    if type(dtype) == "table" then
        for field in pairs(dtype) do
            assert(field == "activations", "unknown autocast option: " .. tostring(field))
        end
        return precision.activation_scope(dtype.activations, fn, ...)
    end
    if dtype == "float16" then return precision.activation_scope(dtype, fn, ...) end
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

local function like_options(value, options, name)
    local state = assert(tensor.state(value), name .. " expects a tensor")
    options = options or {}
    assert(type(options) == "table", name .. " options must be a table")
    for key in pairs(options) do
        assert(key == "dtype" or key == "device" or key == "requires_grad",
            "unknown tensor option: " .. tostring(key))
    end
    assert(options.requires_grad == nil or type(options.requires_grad) == "boolean",
        "requires_grad must be a boolean")
    return state, options
end

local function filled_like(value, fill, options, name)
    local state, opts = like_options(value, options, name)
    return construct(tensor.full, value:shape(), fill, {
        dtype = opts.dtype or state.buffer.dtype,
        device = opts.device or state.buffer.device,
        requires_grad = opts.requires_grad,
    })
end

local function zeros_like(value, options)
    return filled_like(value, 0, options, "zeros_like")
end

local function ones_like(value, options)
    return filled_like(value, 1, options, "ones_like")
end

local function full_like(value, fill, options)
    return filled_like(value, fill, options, "full_like")
end

local function sampled_like(value, source, options, normal, name)
    local state, opts = like_options(value, options, name)
    assert(source ~= nil, name .. " requires a random generator or key")
    local format = dtype.resolve(opts.dtype or state.buffer.dtype).name
    assert(dtype.is_floating(format), name .. " requires a floating-point dtype")
    local draw = normal and random.randn or random.rand
    local result = draw(value:shape(), source, {
        dtype = "float32",
        device = opts.device or state.buffer.device,
    })
    if format ~= "float32" then result = result:cast(format) end
    if opts.requires_grad then return tape.require_grad(result, true) end
    return result
end

local function rand_like(value, source, options)
    return sampled_like(value, source, options, false, "rand_like")
end

local function randn_like(value, source, options)
    return sampled_like(value, source, options, true, "randn_like")
end

local function linspace(start, stop, steps, options)
    if type(steps) == "table" and options == nil then
        options, steps = steps, nil
    end
    if steps == nil then steps = 100 end
    assert(type(start) == "number" and start == start and math.abs(start) < math.huge,
        "linspace start must be a finite number")
    assert(type(stop) == "number" and stop == stop and math.abs(stop) < math.huge,
        "linspace stop must be a finite number")
    assert(type(steps) == "number" and steps >= 0 and steps < 2^53 and steps % 1 == 0,
        "linspace steps must be a non-negative integer")
    options = options or {}
    assert(type(options) == "table", "linspace options must be a table")
    for key in pairs(options) do
        assert(key == "dtype" or key == "device" or key == "requires_grad",
            "unknown tensor option: " .. tostring(key))
    end
    assert(options.requires_grad == nil or type(options.requires_grad) == "boolean",
        "requires_grad must be a boolean")
    local format = dtype.resolve(options.dtype).name
    assert(dtype.is_floating(format), "linspace requires a floating-point dtype")
    local values = {}
    if steps == 1 then
        values[1] = start
    elseif steps > 1 then
        local span = stop - start
        for index = 1, steps do
            values[index] = start + span * ((index - 1) / (steps - 1))
        end
    end
    local result = tensor.new(values, { steps }, { dtype = format, device = options.device })
    if options.requires_grad then return tape.require_grad(result, true) end
    return result
end

local api = registry.export({
    tensor = function(values, shape, options) return construct(tensor.new, values, shape, options) end,
    zeros = function(shape, options) return full(shape, 0, options) end,
    ones = function(shape, options) return full(shape, 1, options) end,
    full = full,
    zeros_like = zeros_like, ones_like = ones_like, full_like = full_like,
    rand_like = rand_like, randn_like = randn_like, linspace = linspace,
    clamp = transforms.clamp, clip = transforms.clip, square = transforms.square, rsqrt = transforms.rsqrt,
    gt = comparisons.gt, ge = comparisons.ge, ne = comparisons.ne,
    flatten = shape_ops.flatten,
    roll = movement.roll, flip = movement.flip, index_select = movement.index_select,
    repeat_interleave = movement.repeat_interleave, meshgrid = movement.meshgrid,
    tril = movement.tril, triu = movement.triu, masked_select = movement.masked_select,
    searchsorted = movement.searchsorted, one_hot = movement.one_hot, bincount = movement.bincount,
    arange = tensor.arange,
    logsumexp = logsumexp,
    cumsum = cumsum,
    clone = transfer.clone, to_table = transfer.to_table,
    indices = tensor.new_indices, gather = indexed.gather, take_along_axis = indexed.take_along_axis,
    topk = order.topk, sort = order.sort, argsort = order.argsort,
    nonzero = nonzero,
    pad = pad,
    scatter = indexed.scatter, scatter_add = indexed.scatter_add, concat = joining.concat, stack = joining.stack,
    split = splitting.split, chunk = splitting.chunk,
    rand = random.rand, randn = random.randn,
    randint = random.randint, bernoulli = random.bernoulli, categorical = random.categorical,
    einsum = einsum,
    linalg = linalg_ops,
    sample_token = require("snowmoon.ops.token_sampling"),
    generation = generation,
    random = { generator = random.generator, key = random.key, fold_in = random.fold_in },
    grad = functional.grad, value_and_grad = functional.value_and_grad,
    jvp = function(fn, primals, tangents) return forward.jvp(tape.forward_input, fn, primals, tangents) end,
    vmap = require("snowmoon.jit.vmap"),
    no_grad = tape.no_grad, custom_gradient = custom_gradient, register_op = register_op, jit = compile,
    export_onnx = require("snowmoon.jit.onnx"),
    to_dlpack = dlpack.export, from_dlpack = dlpack.import,
    matmul_precision = cuda_matmul.with_precision, autocast = autocast,
    remat = remat.wrap, remat_scope = remat_policy.scope,
    checkpoint = require("snowmoon.checkpoint.init"),
    distributed = require("snowmoon.distributed.init"),
    testing = require("snowmoon.testing"),
    nn = {
        QuantizedLinear = require("snowmoon.nn.quantized_linear").new,
        quantize_linear = require("snowmoon.nn.quantized_linear").from_weight,
        init = require("snowmoon.nn.init"),
        lora = { attach = lora.attach, parameters = lora.parameters },
        Module = Module, Sequential = container.Sequential, ModuleList = container.ModuleList,
        Identity = container.Identity, Flatten = container.Flatten,
        Linear = Linear, Conv1d = Conv1d, Conv2d = Conv2d, Conv3d = Conv3d,
        ReLU = activation.ReLU, LeakyReLU = activation.LeakyReLU, ELU = activation.ELU, SELU = activation.SELU,
        GELU = activation.GELU, SiLU = activation.SiLU, Sigmoid = activation.Sigmoid, Tanh = activation.Tanh,
        Softmax = activation.Softmax, LogSoftmax = activation.LogSoftmax,
        relu = activation.relu, leaky_relu = activation.leaky_relu, elu = activation.elu, selu = activation.selu,
        sigmoid = activation.sigmoid, tanh = activation.tanh, swiglu = activation.swiglu,
        LSTM = recurrent.LSTM, LSTMCell = recurrent.LSTMCell, GRU = recurrent.GRU, GRUCell = recurrent.GRUCell,
        ConvTranspose1d = conv_transpose.ConvTranspose1d, ConvTranspose2d = conv_transpose.ConvTranspose2d,
        MaxPool2d = pooling.MaxPool2d, AvgPool2d = pooling.AvgPool2d, resize2d = resize2d,
        MaxPool3d = volume_pooling.MaxPool3d, AvgPool3d = volume_pooling.AvgPool3d,
        AdaptiveMaxPool2d = volume_pooling.AdaptiveMaxPool2d, AdaptiveAvgPool2d = volume_pooling.AdaptiveAvgPool2d,
        AdaptiveMaxPool3d = volume_pooling.AdaptiveMaxPool3d, AdaptiveAvgPool3d = volume_pooling.AdaptiveAvgPool3d,
        cross_entropy = cross_entropy, binary_cross_entropy_with_logits = binary_cross_entropy_with_logits,
        mse_loss = regression_loss.mse_loss, l1_loss = regression_loss.l1_loss, huber_loss = regression_loss.huber_loss,
        kl_div = kl_div,
        CrossEntropyLoss = criteria.CrossEntropyLoss, MSELoss = criteria.MSELoss, L1Loss = criteria.L1Loss,
        HuberLoss = criteria.HuberLoss, BCEWithLogitsLoss = criteria.BCEWithLogitsLoss, KLDivLoss = criteria.KLDivLoss,
        Dropout = Dropout, dropout = dropout,
        Embedding = embedding.Embedding, EmbeddingBag = embedding.EmbeddingBag, embedding_bag = embedding.apply_bag,
        LayerNorm = LayerNorm, BatchNorm = BatchNorm,
        GroupNorm = group_norm.GroupNorm, InstanceNorm = group_norm.InstanceNorm,
        group_norm = group_norm.group_norm, instance_norm = group_norm.instance_norm,
        Attention = Attention, gelu = gelu, gelu_linear = activation_linear.gelu,
        TransformerEncoderLayer = transformer.TransformerEncoderLayer,
        TransformerEncoder = transformer.TransformerEncoder,
        TransformerDecoderLayer = transformer.TransformerDecoderLayer,
        TransformerDecoder = transformer.TransformerDecoder,
        Transformer = transformer.Transformer,
        relu_linear = activation_linear.relu, silu_linear = activation_linear.silu,
        KVCache = require("snowmoon.nn.kv_cache").new,
        RMSNorm = rms_norm.module, rms_norm = rms_norm.apply,
        silu = silu,
        scaled_dot_product_attention = scaled_dot_product_attention,
        rope = rope.apply, rope_tables = rope.tables,
        softmax = softmax.softmax, log_softmax = softmax.log_softmax,
        ctc_loss = ctc_loss, ctc_decode = ctc_decode,
    },
    optim = { SGD = SGD, Adam = Adam, AdamW = AdamW,
        Adamax = require("snowmoon.optim.adamax"),
        NAdam = require("snowmoon.optim.nadam"),
        Adadelta = require("snowmoon.optim.adadelta"),
        Adafactor = require("snowmoon.optim.adafactor"),
        Shampoo = require("snowmoon.optim.shampoo"),
        Muon = require("snowmoon.optim.muon"),
        SOAP = require("snowmoon.optim.soap"),
        LBFGS = require("snowmoon.optim.lbfgs"),
        schedules = schedules,
        GradScaler = require("snowmoon.optim.grad_scaler"),
        MasterWeights = require("snowmoon.optim.master_weights"),
        Adagrad = require("snowmoon.optim.adagrad"), RMSprop = require("snowmoon.optim.rmsprop"),
        clip_grad_norm_ = grad_clip.clip_grad_norm_, clip_by_global_norm = grad_clip.clip_by_global_norm,
        accumulate_gradients = accumulate_gradients },
    data = { batches = batches, stream = require("snowmoon.data.stream"), lines = require("snowmoon.data.lines"),
        jsonl = require("snowmoon.data.jsonl"), csv = require("snowmoon.data.csv"),
        shard = require("snowmoon.data.shard"),
        prefetch = require("snowmoon.data.prefetch"),
        wav = wav, log_mel = log_mel, word_errors = word_errors },
    tokenizer = tokenizer,
    metrics = { accuracy = classification_metrics.accuracy, iou = classification_metrics.iou,
        precision = classification_metrics.precision, recall = classification_metrics.recall,
        f1 = classification_metrics.f1, confusion_matrix = confusion_metrics.confusion_matrix,
        roc_auc = ranking_metrics.roc_auc, average_precision = ranking_metrics.average_precision,
        roc_curve = ranking_metrics.roc_curve, precision_recall_curve = ranking_metrics.precision_recall_curve,
        balanced_accuracy = standard_metrics.balanced_accuracy,
        mcc = standard_metrics.mcc, matthews_corrcoef = standard_metrics.matthews_corrcoef,
        calibration_error = standard_metrics.calibration_error,
        calibration_curve = standard_metrics.calibration_curve,
        classification_report = report_metrics.classification_report,
        multilabel_accuracy = multilabel_metrics.multilabel_accuracy,
        multilabel_precision = multilabel_metrics.multilabel_precision,
        multilabel_recall = multilabel_metrics.multilabel_recall,
        multilabel_f1 = multilabel_metrics.multilabel_f1,
        multilabel_iou = multilabel_metrics.multilabel_iou,
        classwise_calibration_error = standard_metrics.classwise_calibration_error,
        perplexity = text_metrics.perplexity, bleu = text_metrics.bleu, rouge = text_metrics.rouge },
    cuda = { graph = require("snowmoon.jit.cuda_graph"), is_available = cuda.is_available, deterministic = precision.deterministic,
        Stream = streams.new, Event = streams.event, current_stream = streams.current, default_stream = streams.default,
        synchronize = streams.synchronize_device,
        is_deterministic = precision.is_deterministic },
    metal = { is_available = metal.is_available, synchronize = metal.synchronize, stats = metal.stats,
        set_memory_limit = metal.set_memory_limit },
    rocm = { is_available = rocm.is_available, synchronize = rocm.synchronize, stats = rocm.stats, info = rocm.info },
    memory = { stats = cuda.stats, scope = memory.scope, empty_cache = empty_cache,
        set_limit = set_memory_limit, snapshot = memory_snapshot },
})

for _, name in ipairs({ "eq", "lt", "le", "gt", "ge", "ne" }) do
    api[name] = comparisons[name]
    tensor.bind(name, comparisons[name])
end

local function where(mask, yes, no)
    local condition = tensor.state(mask)
    if condition ~= nil then
        local format = condition.buffer.dtype
        if format == "int32" or format == "int64" or format == "bfloat16" then
            mask = mask:cast("float32"):ne(0)
            local target = tensor.state(yes) or tensor.state(no)
            if target ~= nil then
                local target_dtype = target.buffer.dtype
                if mask:dtype() ~= target_dtype then
                    assert(target_dtype == "float32" or target_dtype == "float64" or target_dtype == "bfloat16",
                        "where alternatives must be float32, float64, or bfloat16 tensors")
                    mask = mask:cast(target_dtype)
                end
            end
        elseif format ~= "bool" and format ~= "float32" and format ~= "float64" then
            error("where mask must be a boolean or numeric tensor", 2)
        elseif format == "float32" or format == "float64" then
            local target = tensor.state(yes) or tensor.state(no)
            if target ~= nil then
                local target_dtype = target.buffer.dtype
                assert(target_dtype == "float32" or target_dtype == "float64" or target_dtype == "bfloat16",
                    "where alternatives must be float32, float64, or bfloat16 tensors")
                if target_dtype ~= format then
                    if format == "float64" then mask = mask:ne(0) end
                    mask = mask:cast(target_dtype)
                end
            end
        end
    end
    return registry.call("where", mask, yes, no)
end
api.where = where
tensor.bind("where", where)

return api
