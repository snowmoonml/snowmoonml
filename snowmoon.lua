-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local engine_version = require("snowmoon.version")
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
local fold = require("snowmoon.nn.fold")
local pooling = require("snowmoon.nn.pool2d")
local pool1d = require("snowmoon.nn.pool1d")
local padding = require("snowmoon.nn.padding")
local similarity = require("snowmoon.nn.similarity")
local bilinear = require("snowmoon.nn.bilinear")
local nll_loss = require("snowmoon.nn.nll_loss")
local upsample = require("snowmoon.nn.upsample")
local normalize_nn = require("snowmoon.nn.normalize")
local triplet_nn = require("snowmoon.nn.triplet")
local multi_margin_nn = require("snowmoon.nn.multi_margin")
local rrelu_nn = require("snowmoon.nn.rrelu")
local layout = require("snowmoon.core.layout")
local inspect = require("snowmoon.core.inspect")
local volume_pooling = require("snowmoon.nn.pool3d")
local resize2d = require("snowmoon.nn.resize2d")
local activation = require("snowmoon.nn.activation")
local container = require("snowmoon.nn.container")
local embedding = require("snowmoon.nn.embedding")
local LayerNorm = require("snowmoon.nn.layer_norm")
local batch_norm_module = require("snowmoon.nn.batch_norm")
local BatchNorm = batch_norm_module.new
local batch_norm_fn = batch_norm_module.batch_norm
local group_norm = require("snowmoon.nn.group_norm")
local nn_functional = require("snowmoon.nn.functional")
local function ranked_norm(base, name, description, ranks)
    return function(channels, options)
        local layer = base(channels, options)
        rawset(layer, "_expected_ranks", ranks)
        rawset(layer, "_rank_name", name)
        rawset(layer, "_rank_description", description)
        return layer
    end
end
local BatchNorm1d = ranked_norm(BatchNorm, "BatchNorm1d", "a rank-2 or rank-3 input", { [2] = true, [3] = true })
local BatchNorm2d = ranked_norm(BatchNorm, "BatchNorm2d", "a rank-4 input", { [4] = true })
local BatchNorm3d = ranked_norm(BatchNorm, "BatchNorm3d", "a rank-5 input", { [5] = true })
local InstanceNorm1d = ranked_norm(group_norm.InstanceNorm, "InstanceNorm1d", "a rank-3 input", { [3] = true })
local InstanceNorm2d = ranked_norm(group_norm.InstanceNorm, "InstanceNorm2d", "a rank-4 input", { [4] = true })
local InstanceNorm3d = ranked_norm(group_norm.InstanceNorm, "InstanceNorm3d", "a rank-5 input", { [5] = true })
local rms_norm = require("snowmoon.nn.rms_norm")
local Attention = require("snowmoon.nn.attention")
local scaled_dot_product_attention = require("snowmoon.nn.scaled_dot_product_attention").run
local rope = require("snowmoon.nn.rope")
local cross_entropy = require("snowmoon.ops.composites.cross_entropy")
local binary_cross_entropy_with_logits = require("snowmoon.nn.binary_cross_entropy")
local regression_loss = require("snowmoon.nn.regression_loss")
local pixel = require("snowmoon.nn.pixel")
local container_extra = require("snowmoon.nn.container_extra")
local kl_div = require("snowmoon.nn.kl_div")
local criteria = require("snowmoon.nn.criterion")
local pad = require("snowmoon.ops.primitives.pad")
local splitting = require("snowmoon.ops.primitives.split")
local ctc_loss = require("snowmoon.ops.composites.ctc")
local ctc_decode = require("snowmoon.nn.ctc_decode"); local ctc_beam_decode = require("snowmoon.nn.ctc_beam_decode")
local dropout = require("snowmoon.ops.composites.dropout")
local Dropout = require("snowmoon.nn.dropout")
local alpha_dropout = require("snowmoon.nn.alpha_dropout")
local lp_pool = require("snowmoon.nn.lp_pool")
local dropout_nd = require("snowmoon.nn.dropout_nd")
local gelu = require("snowmoon.ops.composites.gelu")
local silu = require("snowmoon.ops.primitives.silu")
local activations = require("snowmoon.ops.composites.activations")
local comparisons = require("snowmoon.ops.composites.comparisons")
local transforms = require("snowmoon.ops.composites.transforms")
local inplace = require("snowmoon.ops.composites.inplace")
local shape_ops = require("snowmoon.ops.composites.shape")
local activation_linear = require("snowmoon.nn.activation_linear")
local softmax = require("snowmoon.nn.softmax")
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
local agreement_metrics = require("snowmoon.metrics.agreement")
local probabilistic_metrics = require("snowmoon.metrics.probabilistic")
local regression_metrics = require("snowmoon.metrics.regression")
local hamming_metric = require("snowmoon.metrics.hamming")
local multilabel_metrics = require("snowmoon.metrics.multilabel")
local standard_metrics = require("snowmoon.metrics.standard")
local text_metrics = require("snowmoon.metrics.text")
local evaluation = require("snowmoon.eval.init")
local diagnostics = require("snowmoon.diagnostics.init")
local tokenizer = require("snowmoon.data.tokenizer")
local generation = require("snowmoon.generation.init")
local einsum = require("snowmoon.ops.composites.einsum")
local linalg_ops = require("snowmoon.ops.composites.linalg")
local linear_extra = require("snowmoon.ops.composites.linear_extra")
local statistics_extra = require("snowmoon.ops.composites.statistics_extra")
local indexing_extra = require("snowmoon.ops.composites.indexing_extra")
local transformer = require("snowmoon.nn.transformer")
local batches = require("snowmoon.data.batches")
local chat_data = require("snowmoon.data.chat")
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
tensor.bind("cumprod", movement.cumprod)
tensor.bind("prod", movement.prod)
tensor.bind("logcumsumexp", transforms.logcumsumexp)
tensor.bind("masked_fill", transforms.masked_fill)
tensor.bind("fill_", inplace.fill_)
tensor.bind("zero_", inplace.zero_)
tensor.bind("nan_to_num_", inplace.nan_to_num_)
tensor.bind("clamp_", inplace.clamp_)
tensor.bind("clamp_min_", inplace.clamp_min_)
tensor.bind("clamp_max_", inplace.clamp_max_)
tensor.bind("masked_fill_", inplace.masked_fill_)
tensor.bind("masked_scatter_", inplace.masked_scatter_)
tensor.bind("logical_not_", inplace.logical_not_)
tensor.bind("square_", inplace.square_); tensor.bind("relu_", inplace.relu_); tensor.bind("sigmoid_", inplace.sigmoid_); tensor.bind("tanh_", inplace.tanh_); tensor.bind("exp_", inplace.exp_); tensor.bind("log_", inplace.log_); tensor.bind("sqrt_", inplace.sqrt_); tensor.bind("abs_", inplace.abs_); tensor.bind("neg_", inplace.neg_); tensor.bind("argwhere", movement.argwhere)
tensor.bind("rsqrt_", inplace.rsqrt_)
tensor.bind("floor_", inplace.floor_)
tensor.bind("ceil_", inplace.ceil_)
tensor.bind("trunc_", inplace.trunc_)
tensor.bind("round_", inplace.round_)
tensor.bind("frac_", inplace.frac_)
tensor.bind("log2_", inplace.log2_)
tensor.bind("log10_", inplace.log10_)
tensor.bind("reciprocal_", inplace.reciprocal_)
tensor.bind("deg2rad_", inplace.deg2rad_)
tensor.bind("rad2deg_", inplace.rad2deg_)
tensor.bind("copysign_", inplace.copysign_)
tensor.bind("heaviside_", inplace.heaviside_)
tensor.bind("xlogy_", inplace.xlogy_)
tensor.bind("logical_and_", inplace.logical_and_)
tensor.bind("logical_or_", inplace.logical_or_)
tensor.bind("logical_xor_", inplace.logical_xor_)
tensor.bind("hypot_", inplace.hypot_)
tensor.bind("lerp_", inplace.lerp_)
tensor.bind("addcmul_", inplace.addcmul_)
tensor.bind("addcdiv_", inplace.addcdiv_)
tensor.bind("remainder_", inplace.remainder_)
tensor.bind("fmod_", inplace.fmod_)
tensor.bind("element_size", inspect.element_size)
tensor.bind("storage_offset", inspect.storage_offset)
tensor.bind("nbytes", inspect.nbytes)
tensor.bind("masked_scatter", transforms.masked_scatter)
tensor.bind("logit", transforms.logit)
tensor.bind("bucketize", movement.bucketize)
tensor.bind("floor", transforms.floor)
tensor.bind("ceil", transforms.ceil)
tensor.bind("trunc", transforms.trunc)
tensor.bind("round", transforms.round)
tensor.bind("remainder", transforms.remainder)
tensor.bind("fmod", transforms.fmod)
tensor.bind("frac", transforms.frac)
tensor.bind("rot90", movement.rot90)
tensor.bind("deg2rad", transforms.deg2rad)
tensor.bind("rad2deg", transforms.rad2deg)
tensor.bind("xlogy", transforms.xlogy)
tensor.bind("heaviside", transforms.heaviside)
tensor.bind("copysign", transforms.copysign)
tensor.bind("floor_divide", transforms.floor_divide)
tensor.bind("trunc_divide", transforms.trunc_divide)
tensor.bind("nanprod", transforms.nanprod)
tensor.bind("nanargmax", transforms.nanargmax)
tensor.bind("nanargmin", transforms.nanargmin)
tensor.bind("narrow", shape_ops.narrow)
tensor.bind("unflatten", shape_ops.unflatten)
tensor.bind("take", movement.take)
tensor.bind("median", statistics_extra.median)
tensor.bind("index_add", indexing_extra.index_add)
tensor.bind("index_add_", indexing_extra.index_add_)
tensor.bind("index_copy", indexing_extra.index_copy)
tensor.bind("index_copy_", indexing_extra.index_copy_)
tensor.bind("index_fill", indexing_extra.index_fill)
tensor.bind("index_fill_", indexing_extra.index_fill_)
tensor.bind("gather_nd", indexing_extra.gather_nd); tensor.bind("scatter_nd", indexing_extra.scatter_nd)
tensor.bind("normalize_", normalize_nn.normalize_)
tensor.bind("sign_", inplace.sign_)
tensor.bind("tril_", inplace.tril_)
tensor.bind("triu_", inplace.triu_)
tensor.bind("kthvalue", statistics_extra.kthvalue); tensor.bind("quantile", statistics_extra.quantile); tensor.bind("lu", linalg_ops.lu)
tensor.bind("trapezoid", statistics_extra.trapezoid)
tensor.bind("cumulative_trapezoid", statistics_extra.cumulative_trapezoid)
tensor.bind("atleast_1d", shape_ops.atleast_1d)
tensor.bind("atleast_2d", shape_ops.atleast_2d)
tensor.bind("atleast_3d", shape_ops.atleast_3d)
tensor.bind("itemsize", inspect.itemsize)
tensor.bind("is_same_size", inspect.is_same_size)
tensor.bind("view_as", shape_ops.view_as)
tensor.bind("reshape_as", shape_ops.reshape_as)
tensor.bind("expand_as", shape_ops.expand_as)
tensor.bind("isclose", transforms.isclose)
tensor.bind("sign", transforms.sign)
tensor.bind("nan_to_num", transforms.nan_to_num)
tensor.bind("logical_not", transforms.logical_not)
tensor.bind("logical_and", transforms.logical_and)
tensor.bind("logical_or", transforms.logical_or)
tensor.bind("logical_xor", transforms.logical_xor)
tensor.bind("isposinf", transforms.isposinf)
tensor.bind("isneginf", transforms.isneginf)
tensor.bind("addcmul", transforms.addcmul)
tensor.bind("addcdiv", transforms.addcdiv)
tensor.bind("lerp", transforms.lerp)
tensor.bind("hypot", transforms.hypot)
tensor.bind("logaddexp2", transforms.logaddexp2)
tensor.bind("nansum", transforms.nansum)
tensor.bind("nanmean", transforms.nanmean)
tensor.bind("nanvar", transforms.nanvar)
tensor.bind("nanstd", transforms.nanstd)
tensor.bind("nanmax", transforms.nanmax)
tensor.bind("flip", movement.flip)
tensor.bind("fliplr", movement.fliplr)
tensor.bind("flipud", movement.flipud)
tensor.bind("index_select", movement.index_select)
tensor.bind("repeat_interleave", movement.repeat_interleave)
tensor.bind("tril", movement.tril)
tensor.bind("triu", movement.triu)
tensor.bind("masked_select", movement.masked_select)
tensor.bind("searchsorted", movement.searchsorted)
tensor.bind("one_hot", movement.one_hot)
tensor.bind("bincount", movement.bincount)
tensor.bind("diag", linalg_ops.diag)
tensor.bind("trace", linalg_ops.trace)
tensor.bind("outer", linalg_ops.outer)
tensor.bind("norm", linalg_ops.vector_norm)
tensor.bind("dot", linalg_ops.dot)
tensor.bind("cross", linalg_ops.cross)
tensor.bind("diag_embed", linalg_ops.diag_embed)
tensor.bind("diagonal", linalg_ops.diagonal)
tensor.bind("diagflat", linalg_ops.diagflat)
tensor.bind("matrix_norm", linalg_ops.matrix_norm)
tensor.bind("vector_norm", linalg_ops.vector_norm)
tensor.bind("det", linalg_ops.det)
tensor.bind("inv", linalg_ops.inv)
tensor.bind("solve", linalg_ops.solve)
tensor.bind("cholesky", linalg_ops.cholesky)
tensor.bind("qr", linalg_ops.qr)
tensor.bind("pinv", linalg_ops.pinv)
tensor.bind("lstsq", linalg_ops.lstsq)
tensor.bind("matrix_rank", linalg_ops.matrix_rank)
tensor.bind("cond", linalg_ops.cond)
tensor.bind("slogdet", linalg_ops.slogdet)
tensor.bind("tensorinv", linalg_ops.tensorinv)
tensor.bind("matrix_power", linalg_ops.matrix_power)
tensor.bind("matrix_exp", linalg_ops.matrix_exp)
tensor.bind("polar", linalg_ops.polar)
tensor.bind("vander", linalg_ops.vander)
tensor.bind("solve_triangular", linalg_ops.solve_triangular)
tensor.bind("cholesky_solve", linalg_ops.cholesky_solve)
tensor.bind("cholesky_inverse", linalg_ops.cholesky_inverse)
tensor.bind("cov", linalg_ops.cov)
tensor.bind("corrcoef", linalg_ops.corrcoef)
tensor.bind("svd", linalg_ops.svd)
tensor.bind("eigh", linalg_ops.eigh)
tensor.bind("svdvals", linalg_ops.svdvals)
tensor.bind("eigvalsh", linalg_ops.eigvalsh)
tensor.bind("orth", linalg_ops.orth)

tensor.bind("tile", movement.tile)
tensor.bind("unbind", movement.unbind)
tensor.bind("movedim", movement.movedim)
tensor.bind("moveaxis", movement.moveaxis)
tensor.bind("swapaxes", movement.swapaxes)
tensor.bind("swapdims", movement.swapdims)
tensor.bind("diff", transforms.diff)
tensor.bind("nanmin", transforms.nanmin)
tensor.bind("clamp_min", transforms.clamp_min)
tensor.bind("clamp_max", transforms.clamp_max)
tensor.bind("clip_min", transforms.clip_min)
tensor.bind("clip_max", transforms.clip_max)
tensor.bind("reciprocal", transforms.reciprocal)
tensor.bind("log2", transforms.log2)
tensor.bind("log10", transforms.log10)
tensor.bind("count_nonzero", transforms.count_nonzero)
tensor.bind("normalize", normalize_nn.normalize)
tensor.bind("relu", activations.relu)
tensor.bind("gelu", gelu)
tensor.bind("silu", silu)
tensor.bind("swish", silu)
tensor.bind("mish", activation.mish)
tensor.bind("hardswish", activation.hardswish)
tensor.bind("softsign", activation.softsign)
tensor.bind("hardsigmoid", activation.hardsigmoid)
tensor.bind("hardtanh", activation.hardtanh)
tensor.bind("tanhshrink", activation.tanhshrink)
tensor.bind("log_sigmoid", activation.log_sigmoid)
tensor.bind("threshold", activation.threshold)
tensor.bind("softshrink", activation.softshrink)
tensor.bind("hardshrink", activation.hardshrink)
tensor.bind("relu6", activation.relu6)
tensor.bind("celu", activation.celu)
tensor.bind("softmin", activation.softmin)
tensor.bind("softmax", softmax.softmax)
tensor.bind("log_softmax", softmax.log_softmax)
tensor.bind("glu", activation.glu)
tensor.bind("swiglu", activation.swiglu)
tensor.bind("prelu", activation.prelu)
tensor.bind("layer_norm", nn_functional.layer_norm)
tensor.bind("group_norm", group_norm.group_norm)
tensor.bind("instance_norm", group_norm.instance_norm)
tensor.bind("rms_norm", rms_norm.apply)
tensor.bind("local_response_norm", activation.local_response_norm)
tensor.bind("pairwise_distance", similarity.pairwise_distance)
tensor.bind("dropout", dropout)
tensor.bind("channel_shuffle", pixel.channel_shuffle)
tensor.bind("pixel_shuffle", pixel.pixel_shuffle)
tensor.bind("pixel_unshuffle", pixel.pixel_unshuffle)
tensor.bind("cosine_similarity", similarity.cosine_similarity)
tensor.bind("cosine_embedding_loss", similarity.cosine_embedding_loss)
tensor.bind("triplet_margin_loss", triplet_nn.triplet_margin_loss)
tensor.bind("triplet_margin_with_distance_loss", triplet_nn.triplet_margin_with_distance_loss)
tensor.bind("multi_margin_loss", multi_margin_nn.multi_margin_loss)
tensor.bind("scaled_dot_product_attention", scaled_dot_product_attention)
tensor.bind("embedding_bag", embedding.apply_bag)
tensor.bind("leaky_relu", activations.leaky_relu)
tensor.bind("elu", activations.elu)
tensor.bind("selu", activations.selu)

local function empty_cache() capture.require_eager("empty_cache"); cuda.empty_cache() end
local function set_memory_limit(bytes) capture.require_eager("setting the CUDA pool limit"); return cuda.set_limit(bytes) end

local function memory_stats(device) capture.require_eager("reading memory usage"); if device == "cpu" then local stats = require("snowmoon.core.storage").cpu_stats(); stats.backend = "cpu"; return stats end; assert(device == nil or device == "cuda", "memory.stats expects cuda or cpu"); return cuda.stats() end; local function memory_snapshot(device) capture.require_eager("reading memory usage"); if device == "cpu" then return { backend = "cpu", pool = memory_stats("cpu"), bins = {}, device = { available = false } } end; assert(device == nil or device == "cuda", "memory.snapshot expects cuda or cpu"); return cuda.snapshot() end
local function memory_reset_peak(device) capture.require_eager("resetting memory peak"); if device == "cpu" then require("snowmoon.core.storage").reset_cpu_peak(); return end; assert(device == nil or device == "cuda", "memory.reset_peak expects cuda or cpu"); return cuda.reset_peak() end

local function autocast(dtype, fn, ...)
    if type(dtype) == "table" then
        for field in pairs(dtype) do
            assert(field == "activations" or field == "matmul", "unknown autocast option: " .. tostring(field))
        end
        local activations, matmul = dtype.activations, dtype.matmul
        if matmul == nil then return precision.activation_scope(activations, fn, ...) end
        if matmul == "bfloat16" then
            assert(cuda_matmul.supports_fast_bfloat16(), "BF16 matmul training requires CUDA compute capability 8.0 or newer")
        end
        return cuda_matmul.with_precision(matmul, function(...)
            if activations == nil then return fn(...) end
            return precision.activation_scope(activations, fn, ...)
        end, ...)
    end
    if dtype == "float16" then return precision.activation_scope(dtype, fn, ...) end
    if dtype == "bfloat16" then assert(cuda_matmul.supports_fast_bfloat16(), "BF16 autocast requires CUDA compute capability 8.0 or newer") end
    return precision.scope("autocast", dtype, fn, ...)
end

local creation = require("snowmoon.autograd.creation")
local construct, full, like_options = creation.construct, creation.full, creation.like_options
local filled_like, zeros_like, ones_like = creation.filled_like, creation.zeros_like, creation.ones_like
local full_like, sampled_like, rand_like = creation.full_like, creation.sampled_like, creation.rand_like
local randn_like, logspace, linspace = creation.randn_like, creation.logspace, creation.linspace
local geomspace = creation.geomspace

local api = registry.export({
    version = engine_version,
    tensor = function(values, shape, options) return construct(tensor.new, values, shape, options) end,
    shape = inspect.shape, size = inspect.size, stride = inspect.stride,
    numel = inspect.numel, device = inspect.device, dtype = inspect.dtype,
    element_size = inspect.element_size, itemsize = inspect.itemsize,
    storage_offset = inspect.storage_offset, nbytes = inspect.nbytes,
    is_same_size = inspect.is_same_size,
    item = inspect.item, dim = inspect.dim, ndim = inspect.dim, contiguous = inspect.contiguous,
    requires_grad = inspect.requires_grad, requires_grad_ = inspect.requires_grad_,
    strides = inspect.strides, offset = inspect.offset, is_contiguous = inspect.is_contiguous,
    is_floating_point = inspect.is_floating_point, is_integer = inspect.is_integer,
    is_bool = inspect.is_bool, is_cpu = inspect.is_cpu, is_cuda = inspect.is_cuda,
    zeros = function(shape, options) return full(shape, 0, options) end,
    ones = function(shape, options) return full(shape, 1, options) end,
    full = full,
    zeros_like = zeros_like, ones_like = ones_like, full_like = full_like,
    rand_like = rand_like, randn_like = randn_like, linspace = linspace, logspace = logspace,
    geomspace = geomspace,
    clamp = transforms.clamp, clip = transforms.clip,
    clamp_min = transforms.clamp_min, clamp_max = transforms.clamp_max,
    clip_min = transforms.clip_min, clip_max = transforms.clip_max,
    reciprocal = transforms.reciprocal, log2 = transforms.log2, log10 = transforms.log10,
    masked_fill = transforms.masked_fill, masked_scatter = transforms.masked_scatter,
    fill_ = inplace.fill_, zero_ = inplace.zero_,
    nan_to_num_ = inplace.nan_to_num_, clamp_ = inplace.clamp_,
    clamp_min_ = inplace.clamp_min_, clamp_max_ = inplace.clamp_max_,
    remainder_ = inplace.remainder_, fmod_ = inplace.fmod_,
    masked_fill_ = inplace.masked_fill_, masked_scatter_ = inplace.masked_scatter_,
    logical_not_ = inplace.logical_not_, square_ = inplace.square_, rsqrt_ = inplace.rsqrt_,
    floor_ = inplace.floor_, ceil_ = inplace.ceil_, trunc_ = inplace.trunc_,
    round_ = inplace.round_, frac_ = inplace.frac_,
    log2_ = inplace.log2_, log10_ = inplace.log10_, reciprocal_ = inplace.reciprocal_,
    deg2rad_ = inplace.deg2rad_, rad2deg_ = inplace.rad2deg_,
    copysign_ = inplace.copysign_, heaviside_ = inplace.heaviside_, xlogy_ = inplace.xlogy_,
    logical_and_ = inplace.logical_and_, logical_or_ = inplace.logical_or_,
    logical_xor_ = inplace.logical_xor_, hypot_ = inplace.hypot_, lerp_ = inplace.lerp_, relu_ = inplace.relu_, sigmoid_ = inplace.sigmoid_, tanh_ = inplace.tanh_, exp_ = inplace.exp_, log_ = inplace.log_, sqrt_ = inplace.sqrt_, abs_ = inplace.abs_, neg_ = inplace.neg_,
    addcmul_ = inplace.addcmul_, addcdiv_ = inplace.addcdiv_,
    logit = transforms.logit, count_nonzero = transforms.count_nonzero,
    finfo = inspect.finfo, iinfo = inspect.iinfo,
    logcumsumexp = transforms.logcumsumexp, nan_to_num = transforms.nan_to_num,
    isposinf = transforms.isposinf, isneginf = transforms.isneginf,
    nansum = transforms.nansum, nanmean = transforms.nanmean,
    nanmax = transforms.nanmax, nanmin = transforms.nanmin,
    nanvar = transforms.nanvar, nanstd = transforms.nanstd,
    logical_not = transforms.logical_not, logical_and = transforms.logical_and,
    logical_or = transforms.logical_or, logical_xor = transforms.logical_xor,
    isclose = transforms.isclose,
    addcmul = transforms.addcmul, addcdiv = transforms.addcdiv, lerp = transforms.lerp,
    hypot = transforms.hypot, logaddexp2 = transforms.logaddexp2,
    diff = transforms.diff, sign = transforms.sign,
    square = transforms.square, rsqrt = transforms.rsqrt,
    floor = transforms.floor, ceil = transforms.ceil, trunc = transforms.trunc,
    round = transforms.round, remainder = transforms.remainder,
    fmod = transforms.fmod, frac = transforms.frac,
    floor_divide = transforms.floor_divide, trunc_divide = transforms.trunc_divide,
    nanprod = transforms.nanprod, nanargmax = transforms.nanargmax, nanargmin = transforms.nanargmin,
    isin = transforms.isin,
    deg2rad = transforms.deg2rad, rad2deg = transforms.rad2deg,
    xlogy = transforms.xlogy, heaviside = transforms.heaviside, copysign = transforms.copysign,
    gt = comparisons.gt, ge = comparisons.ge, ne = comparisons.ne,
    relu = activation.relu, leaky_relu = activation.leaky_relu,
    elu = activation.elu, selu = activation.selu,
    gelu = gelu, silu = silu, swish = silu,
    mish = activation.mish, hardswish = activation.hardswish, softsign = activation.softsign,
    hardsigmoid = activation.hardsigmoid, hardtanh = activation.hardtanh,
    tanhshrink = activation.tanhshrink, log_sigmoid = activation.log_sigmoid,
    threshold = activation.threshold, softshrink = activation.softshrink,
    hardshrink = activation.hardshrink, relu6 = activation.relu6,
    celu = activation.celu, softmin = activation.softmin,
    softmax = softmax.softmax, log_softmax = softmax.log_softmax,
    glu = activation.glu, swiglu = activation.swiglu, prelu = activation.prelu,
    layer_norm = nn_functional.layer_norm, group_norm = group_norm.group_norm,
    instance_norm = group_norm.instance_norm, rms_norm = rms_norm.apply,
    local_response_norm = activation.local_response_norm,
    rrelu = rrelu_nn.rrelu, batch_norm = batch_norm_fn,
    gelu_linear = activation_linear.gelu, relu_linear = activation_linear.relu,
    silu_linear = activation_linear.silu, resize2d = resize2d,
    rope = rope.apply, rope_tables = rope.tables, ctc_decode = ctc_decode, ctc_beam_decode = ctc_beam_decode,
    quantize_linear = require("snowmoon.nn.quantized_linear").from_weight,
    count_parameters = function(model, trainable)
        assert(type(model) == "table" and type(model.num_parameters) == "function",
            "count_parameters expects a module")
        return model:num_parameters(trainable)
    end,
    pairwise_distance = similarity.pairwise_distance,
    dropout = dropout, dropout1d = nn_functional.dropout1d,
    dropout2d = nn_functional.dropout2d, dropout3d = nn_functional.dropout3d,
    channel_shuffle = pixel.channel_shuffle,
    pixel_shuffle = pixel.pixel_shuffle, pixel_unshuffle = pixel.pixel_unshuffle,
    cosine_similarity = similarity.cosine_similarity,
    cosine_embedding_loss = similarity.cosine_embedding_loss,
    triplet_margin_loss = triplet_nn.triplet_margin_loss, triplet_margin_with_distance_loss = triplet_nn.triplet_margin_with_distance_loss,
    multi_margin_loss = multi_margin_nn.multi_margin_loss,
    scaled_dot_product_attention = scaled_dot_product_attention,
    embedding_bag = embedding.apply_bag,
    flatten = shape_ops.flatten, narrow = shape_ops.narrow,
    view_as = shape_ops.view_as, reshape_as = shape_ops.reshape_as, expand_as = shape_ops.expand_as,
    atleast_1d = shape_ops.atleast_1d, atleast_2d = shape_ops.atleast_2d, atleast_3d = shape_ops.atleast_3d,
    roll = movement.roll, flip = movement.flip, fliplr = movement.fliplr, flipud = movement.flipud,
    index_select = movement.index_select,
    repeat_interleave = movement.repeat_interleave, meshgrid = movement.meshgrid,
    tril = movement.tril, triu = movement.triu, masked_select = movement.masked_select,
    cumprod = movement.cumprod, cummax = movement.cummax, cummin = movement.cummin,
    prod = movement.prod, cat = joining.concat,
    movedim = movement.movedim, moveaxis = movement.moveaxis,
    swapaxes = movement.swapaxes, swapdims = movement.swapdims,
    tile = movement.tile, unbind = movement.unbind,
    searchsorted = movement.searchsorted, bucketize = movement.bucketize,
    rot90 = movement.rot90, tril_indices = movement.tril_indices, triu_indices = movement.triu_indices,
    unflatten = shape_ops.unflatten, take = movement.take,
    median = statistics_extra.median, kthvalue = statistics_extra.kthvalue, quantile = statistics_extra.quantile,
    index_add = indexing_extra.index_add, index_add_ = indexing_extra.index_add_,
    index_copy = indexing_extra.index_copy, index_copy_ = indexing_extra.index_copy_,
    index_fill = indexing_extra.index_fill, index_fill_ = indexing_extra.index_fill_,
    gather_nd = indexing_extra.gather_nd, scatter_nd = indexing_extra.scatter_nd,
    normalize_ = normalize_nn.normalize_, sign_ = inplace.sign_, tril_ = inplace.tril_, triu_ = inplace.triu_,
    trapezoid = statistics_extra.trapezoid, cumulative_trapezoid = statistics_extra.cumulative_trapezoid,
    cartesian_prod = movement.cartesian_prod, one_hot = movement.one_hot, bincount = movement.bincount,
    arange = creation.arange,
    logsumexp = logsumexp,
    cumsum = cumsum,
    clone = transfer.clone, to_table = transfer.to_table,
    indices = tensor.new_indices, gather = indexed.gather, take_along_axis = indexed.take_along_axis,
    topk = order.topk, sort = order.sort, argsort = order.argsort,
    nonzero = nonzero, argwhere = movement.argwhere,
    pad = pad,
    scatter = indexed.scatter, scatter_add = indexed.scatter_add, concat = joining.concat, stack = joining.stack,
    split = splitting.split, chunk = splitting.chunk,
    json = require("snowmoon.core.json"),
    multinomial = random.categorical,
    allclose = require("snowmoon.testing").allclose,
    rand = random.rand, randn = random.randn, randperm = random.randperm,
    randint = random.randint, bernoulli = random.bernoulli, categorical = random.categorical,
    einsum = einsum,
    linalg = linalg_ops,
    eye = linalg_ops.eye, diag = linalg_ops.diag, trace = linalg_ops.trace,
    qr = linalg_ops.qr, cholesky = linalg_ops.cholesky,
    solve = linalg_ops.solve, inv = linalg_ops.inv,
    det = linalg_ops.det, pinv = linalg_ops.pinv, svd = linalg_ops.svd, lu = linalg_ops.lu,
    eigh = linalg_ops.eigh, lstsq = linalg_ops.lstsq,
    matrix_rank = linalg_ops.matrix_rank, cond = linalg_ops.cond,
    svdvals = linalg_ops.svdvals, eigvalsh = linalg_ops.eigvalsh,
    orth = linalg_ops.orth,
    tensorinv = linalg_ops.tensorinv, multi_dot = linalg_ops.multi_dot,
    diagonal = linalg_ops.diagonal, diagflat = linalg_ops.diagflat,
    matrix_power = linalg_ops.matrix_power, matrix_exp = linalg_ops.matrix_exp,
    matrix_norm = linalg_ops.matrix_norm, vector_norm = linalg_ops.vector_norm,
    cholesky_solve = linalg_ops.cholesky_solve, solve_triangular = linalg_ops.solve_triangular, lu_solve = linalg_ops.lu_solve,
    cholesky_inverse = linalg_ops.cholesky_inverse, slogdet = linalg_ops.slogdet,
    vander = linalg_ops.vander, polar = linalg_ops.polar,
    outer = linalg_ops.outer, dot = linalg_ops.dot, cross = linalg_ops.cross, norm = linalg_ops.vector_norm,
    vecdot = linalg_ops.vecdot, matrix_transpose = linalg_ops.matrix_transpose,
    cg = linalg_ops.cg, bicgstab = linalg_ops.bicgstab, gmres = linalg_ops.gmres, cov = linalg_ops.cov, corrcoef = linalg_ops.corrcoef,
    addmm = linear_extra.addmm, addmv = linear_extra.addmv, addbmm = linear_extra.addbmm,
    cdist = linear_extra.cdist, tensordot = linear_extra.tensordot,
    addr = linear_extra.addr, kron = linear_extra.kron, block_diag = linear_extra.block_diag,
    inner = linear_extra.inner, ger = linear_extra.ger, mm = linear_extra.mm,
    mv = linear_extra.mv, bmm = linear_extra.bmm,
    diag_embed = linalg_ops.diag_embed,
    sample_token = require("snowmoon.ops.token_sampling"),
    generation = generation,
    random = { generator = random.generator, key = random.key, fold_in = random.fold_in,
        multinomial = random.categorical },
    grad = functional.grad, value_and_grad = functional.value_and_grad,
    jvp = function(fn, primals, tangents) return forward.jvp(tape.forward_input, fn, primals, tangents) end,
    vmap = require("snowmoon.jit.vmap"), no_grad = tape.no_grad, custom_gradient = custom_gradient, register_op = register_op,
    jit = compile, jit_export = require("snowmoon.jit.serialize").export, jit_import = require("snowmoon.jit.serialize").import,
    export_onnx = require("snowmoon.jit.onnx"),
    to_dlpack = dlpack.export, from_dlpack = dlpack.import,
    matmul_precision = cuda_matmul.with_precision, autocast = autocast,
    remat = remat.wrap, remat_scope = remat_policy.scope,
    checkpoint = require("snowmoon.checkpoint.init"),
    distributed = require("snowmoon.distributed.init"),
    testing = require("snowmoon.testing"),
    nn = {
        functional = nn_functional,
        QuantizedLinear = require("snowmoon.nn.quantized_linear").new,
        quantize_linear = require("snowmoon.nn.quantized_linear").from_weight,
        init = require("snowmoon.nn.init"),
        lora = { attach = lora.attach, merge = lora.merge, unmerge = lora.unmerge, parameters = lora.parameters },
        Module = Module, Sequential = container.Sequential, ModuleList = container.ModuleList,
        Identity = container.Identity, Flatten = container.Flatten,
        ParameterList = container.ParameterList, ParameterDict = container.ParameterDict,
        ModuleDict = container.ModuleDict,
        count_parameters = function(model, trainable)
            assert(type(model) == "table" and type(model.num_parameters) == "function",
                "count_parameters expects a module")
            return model:num_parameters(trainable)
        end,
        Linear = Linear, Conv1d = Conv1d, Conv2d = Conv2d, Conv3d = Conv3d,
        linear = require("snowmoon.nn.functional").linear,
        pad = require("snowmoon.nn.functional").pad,
        circular_pad1d = require("snowmoon.nn.functional").circular_pad1d,
        circular_pad2d = require("snowmoon.nn.functional").circular_pad2d,
        circular_pad3d = require("snowmoon.nn.functional").circular_pad3d,
        bilinear = bilinear.bilinear, Bilinear = bilinear.Bilinear,
        normalize = normalize_nn.normalize, Normalize = normalize_nn.Normalize,
        triplet_margin_loss = triplet_nn.triplet_margin_loss, triplet_margin_with_distance_loss = triplet_nn.triplet_margin_with_distance_loss,
        TripletMarginLoss = triplet_nn.TripletMarginLoss, TripletMarginWithDistanceLoss = triplet_nn.TripletMarginWithDistanceLoss,
        multi_margin_loss = multi_margin_nn.multi_margin_loss,
        MultiMarginLoss = multi_margin_nn.MultiMarginLoss,
        layer_norm = require("snowmoon.nn.functional").layer_norm,
        conv1d = require("snowmoon.nn.functional").conv1d,
        conv2d = require("snowmoon.nn.functional").conv2d,
        conv3d = require("snowmoon.nn.functional").conv3d,
        conv_transpose1d = require("snowmoon.nn.functional").conv_transpose1d,
        conv_transpose2d = require("snowmoon.nn.functional").conv_transpose2d,
        conv_transpose3d = require("snowmoon.nn.functional").conv_transpose3d,
        unfold1d = require("snowmoon.nn.functional").unfold1d, fold1d = require("snowmoon.nn.functional").fold1d,
        unfold2d = require("snowmoon.nn.functional").unfold2d, fold2d = require("snowmoon.nn.functional").fold2d,
        unfold3d = require("snowmoon.nn.functional").unfold3d, fold3d = require("snowmoon.nn.functional").fold3d,
        unfold = require("snowmoon.nn.functional").unfold, fold = require("snowmoon.nn.functional").fold,
        embedding = require("snowmoon.nn.functional").embedding,
        ReLU = activation.ReLU, LeakyReLU = activation.LeakyReLU, ELU = activation.ELU, SELU = activation.SELU,
        GELU = activation.GELU, SiLU = activation.SiLU, Sigmoid = activation.Sigmoid, Tanh = activation.Tanh,
        Softmax = activation.Softmax, LogSoftmax = activation.LogSoftmax,
        SwiGLU = activation.SwiGLU,
        Softmax2d = activation.Softmax2d, LogSoftmax2d = activation.LogSoftmax2d,
        LogSumExp = activation.LogSumExp,
        LocalResponseNorm = activation.LocalResponseNorm,
        local_response_norm = activation.local_response_norm,
        pairwise_distance = similarity.pairwise_distance, PairwiseDistance = similarity.PairwiseDistance,
        one_hot = movement.one_hot, cdist = linear_extra.cdist,
        batch_norm = batch_norm_fn,
        RReLU = rrelu_nn.RReLU, rrelu = rrelu_nn.rrelu,
        Softplus = activation.Softplus, LogSigmoid = activation.LogSigmoid,
        Hardtanh = activation.Hardtanh, Hardswish = activation.Hardswish, Mish = activation.Mish,
        PReLU = activation.PReLU, Softsign = activation.Softsign, Tanhshrink = activation.Tanhshrink,
        Hardsigmoid = activation.Hardsigmoid, GLU = activation.GLU, Threshold = activation.Threshold,
        Softshrink = activation.Softshrink, CELU = activation.CELU, Softmin = activation.Softmin,
        ReLU6 = activation.ReLU6, Hardshrink = activation.Hardshrink,
        relu = activation.relu, leaky_relu = activation.leaky_relu, elu = activation.elu, selu = activation.selu,
        sigmoid = activation.sigmoid, tanh = activation.tanh, swiglu = activation.swiglu,
        softplus = activation.softplus, log_sigmoid = activation.log_sigmoid,
        hardtanh = activation.hardtanh, hardswish = activation.hardswish, mish = activation.mish,
        prelu = activation.prelu, softsign = activation.softsign, tanhshrink = activation.tanhshrink,
        hardsigmoid = activation.hardsigmoid, glu = activation.glu, threshold = activation.threshold,
        softshrink = activation.softshrink, celu = activation.celu, softmin = activation.softmin,
        relu6 = activation.relu6, hardshrink = activation.hardshrink,
        LSTM = recurrent.LSTM, LSTMCell = recurrent.LSTMCell, GRU = recurrent.GRU, GRUCell = recurrent.GRUCell,
        RNN = recurrent.RNN, RNNCell = recurrent.RNNCell,
        ConvTranspose1d = conv_transpose.ConvTranspose1d, ConvTranspose2d = conv_transpose.ConvTranspose2d,
        ConvTranspose3d = conv_transpose.ConvTranspose3d,
        Unfold1d = fold.Unfold1d, Fold1d = fold.Fold1d, Unfold2d = fold.Unfold2d, Fold2d = fold.Fold2d,
        Unfold3d = fold.Unfold3d, Fold3d = fold.Fold3d, Unfold = fold.Unfold2d, Fold = fold.Fold2d,
        MaxPool2d = pooling.MaxPool2d, AvgPool2d = pooling.AvgPool2d, resize2d = resize2d,
        LPPool2d = lp_pool.LPPool2d,
        MaxPool3d = volume_pooling.MaxPool3d, AvgPool3d = volume_pooling.AvgPool3d,
        LPPool3d = lp_pool.LPPool3d,
        AdaptiveMaxPool2d = volume_pooling.AdaptiveMaxPool2d, AdaptiveAvgPool2d = volume_pooling.AdaptiveAvgPool2d,
        AdaptiveMaxPool3d = volume_pooling.AdaptiveMaxPool3d, AdaptiveAvgPool3d = volume_pooling.AdaptiveAvgPool3d,
        cross_entropy = cross_entropy, binary_cross_entropy_with_logits = binary_cross_entropy_with_logits,
        mse_loss = regression_loss.mse_loss, l1_loss = regression_loss.l1_loss, huber_loss = regression_loss.huber_loss,
        nll_loss = nll_loss.nll_loss, NLLLoss = nll_loss.NLLLoss,
        binary_cross_entropy = regression_loss.binary_cross_entropy,
        hinge_loss = regression_loss.hinge_loss,
        multilabel_soft_margin_loss = regression_loss.multilabel_soft_margin_loss,
        poisson_nll_loss = regression_loss.poisson_nll_loss,
        gaussian_nll_loss = regression_loss.gaussian_nll_loss,
        smooth_l1_loss = regression_loss.smooth_l1_loss,
        margin_ranking_loss = regression_loss.margin_ranking_loss,
        soft_margin_loss = regression_loss.soft_margin_loss,
        hinge_embedding_loss = regression_loss.hinge_embedding_loss,
        kl_div = kl_div,
        CrossEntropyLoss = criteria.CrossEntropyLoss, MSELoss = criteria.MSELoss, L1Loss = criteria.L1Loss,
        HuberLoss = criteria.HuberLoss, SmoothL1Loss = criteria.SmoothL1Loss,
        MarginRankingLoss = criteria.MarginRankingLoss,
        SoftMarginLoss = criteria.SoftMarginLoss, HingeEmbeddingLoss = criteria.HingeEmbeddingLoss,
        PoissonNLLLoss = criteria.PoissonNLLLoss, GaussianNLLLoss = criteria.GaussianNLLLoss,
        MultiLabelSoftMarginLoss = criteria.MultiLabelSoftMarginLoss,
        BCELoss = criteria.BCELoss, HingeLoss = criteria.HingeLoss,
        BCEWithLogitsLoss = criteria.BCEWithLogitsLoss, KLDivLoss = criteria.KLDivLoss,
        CTCLoss = criteria.CTCLoss,
        Dropout = Dropout, Dropout1d = dropout_nd.Dropout1d, Dropout2d = dropout_nd.Dropout2d,
        Dropout3d = dropout_nd.Dropout3d, AlphaDropout = alpha_dropout.AlphaDropout,
        FeatureAlphaDropout = alpha_dropout.FeatureAlphaDropout,
        dropout = dropout, alpha_dropout = alpha_dropout.alpha_dropout,
        feature_alpha_dropout = alpha_dropout.feature_alpha_dropout,
        dropout1d = nn_functional.dropout1d, dropout2d = nn_functional.dropout2d,
        dropout3d = nn_functional.dropout3d,
        Embedding = embedding.Embedding, EmbeddingBag = embedding.EmbeddingBag, embedding_bag = embedding.apply_bag,
        Parameter = function(values, shape, options)
            if options == nil then options = {} end
            assert(type(options) == "table", "Parameter options must be a table")
            for key in pairs(options) do
                assert(key == "device" or key == "dtype" or key == "requires_grad",
                    "unknown Parameter option: " .. tostring(key))
            end
            assert(options.requires_grad == nil or type(options.requires_grad) == "boolean",
                "Parameter requires_grad must be a boolean")
            local result = tensor.new(values, shape, { device = options.device, dtype = options.dtype })
            return tape.require_grad(result, options.requires_grad ~= false)
        end,
        LayerNorm = LayerNorm, BatchNorm = BatchNorm,
        BatchNorm1d = BatchNorm1d, BatchNorm2d = BatchNorm2d, BatchNorm3d = BatchNorm3d,
        GroupNorm = group_norm.GroupNorm, InstanceNorm = group_norm.InstanceNorm,
        InstanceNorm1d = InstanceNorm1d, InstanceNorm2d = InstanceNorm2d, InstanceNorm3d = InstanceNorm3d,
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
        silu = silu, swish = silu, Swish = activation.Swish,
        scaled_dot_product_attention = scaled_dot_product_attention,
        rope = rope.apply, rope_tables = rope.tables,
        softmax = softmax.softmax, log_softmax = softmax.log_softmax,
        cosine_similarity = similarity.cosine_similarity,
        CosineSimilarity = similarity.CosineSimilarity,
        cosine_embedding_loss = similarity.cosine_embedding_loss,
        CosineEmbeddingLoss = similarity.CosineEmbeddingLoss,
        pixel_shuffle = pixel.pixel_shuffle, pixel_unshuffle = pixel.pixel_unshuffle,
        PixelShuffle = pixel.PixelShuffle, PixelUnshuffle = pixel.PixelUnshuffle,
        channel_shuffle = pixel.channel_shuffle, ChannelShuffle = pixel.ChannelShuffle,
        MaxPool1d = pool1d.MaxPool1d, AvgPool1d = pool1d.AvgPool1d, LPPool1d = lp_pool.LPPool1d,
        AdaptiveMaxPool1d = pool1d.AdaptiveMaxPool1d, AdaptiveAvgPool1d = pool1d.AdaptiveAvgPool1d,
        max_pool1d = require("snowmoon.nn.functional").max_pool1d, lp_pool1d = require("snowmoon.nn.functional").lp_pool1d,
        avg_pool1d = require("snowmoon.nn.functional").avg_pool1d,
        adaptive_max_pool1d = require("snowmoon.nn.functional").adaptive_max_pool1d,
        adaptive_avg_pool1d = require("snowmoon.nn.functional").adaptive_avg_pool1d,
        max_pool2d = require("snowmoon.nn.functional").max_pool2d, lp_pool2d = require("snowmoon.nn.functional").lp_pool2d,
        avg_pool2d = require("snowmoon.nn.functional").avg_pool2d,
        adaptive_max_pool2d = require("snowmoon.nn.functional").adaptive_max_pool2d,
        adaptive_avg_pool2d = require("snowmoon.nn.functional").adaptive_avg_pool2d,
        max_pool3d = require("snowmoon.nn.functional").max_pool3d, lp_pool3d = require("snowmoon.nn.functional").lp_pool3d,
        avg_pool3d = require("snowmoon.nn.functional").avg_pool3d,
        adaptive_max_pool3d = require("snowmoon.nn.functional").adaptive_max_pool3d,
        adaptive_avg_pool3d = require("snowmoon.nn.functional").adaptive_avg_pool3d,
        interpolate = require("snowmoon.nn.functional").interpolate,
        upsample = require("snowmoon.nn.functional").upsample,
        ZeroPad2d = padding.ZeroPad2d, ConstantPad2d = padding.ConstantPad2d,
        CircularPad1d = padding.CircularPad1d, CircularPad2d = padding.CircularPad2d,
        CircularPad3d = padding.CircularPad3d,
        ZeroPad1d = padding.ZeroPad1d, ConstantPad1d = padding.ConstantPad1d,
        ZeroPad3d = padding.ZeroPad3d, ConstantPad3d = padding.ConstantPad3d,
        ReflectionPad2d = padding.ReflectionPad2d, ReplicationPad2d = padding.ReplicationPad2d,
        ReflectionPad1d = padding.ReflectionPad1d, ReplicationPad1d = padding.ReplicationPad1d,
        ReflectionPad3d = padding.ReflectionPad3d, ReplicationPad3d = padding.ReplicationPad3d,
        Upsample = upsample.Upsample,
        Unflatten = container_extra.Unflatten,
        Permute = container_extra.Permute, Reshape = container_extra.Reshape,
        ctc_loss = ctc_loss, ctc_decode = ctc_decode, ctc_beam_decode = ctc_beam_decode,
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
        zero_grad = grad_clip.zero_grad, grad_norm = grad_clip.grad_norm,
        clip_grad_norm_ = grad_clip.clip_grad_norm_, clip_by_global_norm = grad_clip.clip_by_global_norm,
        clip_grad_value_ = grad_clip.clip_grad_value_,
        clip_by_global_value = grad_clip.clip_by_global_value,
        accumulate_gradients = accumulate_gradients },
    data = { batches = batches, stream = require("snowmoon.data.stream"), lines = require("snowmoon.data.lines"), mmap = require("snowmoon.data.memmap"),
        jsonl = require("snowmoon.data.jsonl"), csv = require("snowmoon.data.csv"),
        shard = require("snowmoon.data.shard"), shuffle = require("snowmoon.data.shuffle"),
        slice = require("snowmoon.data.slice"), map = require("snowmoon.data.map"),
        filter = require("snowmoon.data.filter"), array = require("snowmoon.data.array"),
        range = require("snowmoon.data.range"),
        filter_map = require("snowmoon.data.filter_map"),
        take_while = require("snowmoon.data.take_while"),
        drop_while = require("snowmoon.data.drop_while"),
        collect = require("snowmoon.data.sinks").collect,
        count = require("snowmoon.data.sinks").count,
        first = require("snowmoon.data.sinks").first,
        each = require("snowmoon.data.sinks").each,
        reduce = require("snowmoon.data.sinks").reduce,
        take = require("snowmoon.data.take"), limit = require("snowmoon.data.take"),
        skip = require("snowmoon.data.skip"),
        tsv = require("snowmoon.data.tsv"),
        cycle = require("snowmoon.data.cycle"),
        chain = require("snowmoon.data.chain"), concat = require("snowmoon.data.chain"),
        zip = require("snowmoon.data.zip"),
        interleave = require("snowmoon.data.interleave"),
        enumerate = require("snowmoon.data.enumerate"),
        window = require("snowmoon.data.window"),
        flat_map = require("snowmoon.data.flat_map"),
        repeat_each = require("snowmoon.data.repeat_each"),
        json = require("snowmoon.data.json"),
        tokenized = require("snowmoon.data.tokenized"),
        pad_sequence = require("snowmoon.data.pad_sequence"),
        pack_sequences = require("snowmoon.data.pack_sequences"),
        document_mask = require("snowmoon.ops.composites.document_mask"),
        select = require("snowmoon.data.select"),
        json_write = require("snowmoon.data.writers").json_write,
        jsonl_write = require("snowmoon.data.writers").jsonl_write,
        csv_write = require("snowmoon.data.writers").csv_write,
        tsv_write = require("snowmoon.data.writers").tsv_write,
        lines_write = require("snowmoon.data.writers").lines_write, bytes_write = require("snowmoon.data.writers").bytes_write,
        chat = chat_data,
        bytes = require("snowmoon.data.bytes"), prefetch = require("snowmoon.data.prefetch"),
        wav = wav, log_mel = log_mel, word_errors = word_errors, webdataset = require("snowmoon.data.webdataset"), npy = require("snowmoon.data.npy") },
    tokenizer = tokenizer,
    eval = evaluation,
    diagnostics = diagnostics,
    metrics = { accuracy = classification_metrics.accuracy, iou = classification_metrics.iou,
        precision = classification_metrics.precision, recall = classification_metrics.recall,
        f1 = classification_metrics.f1, specificity = classification_metrics.specificity,
        specificity_score = classification_metrics.specificity,
        negative_predictive_value = classification_metrics.negative_predictive_value,
        npv = classification_metrics.negative_predictive_value,
        false_positive_rate = classification_metrics.false_positive_rate,
        fpr = classification_metrics.false_positive_rate,
        tpr = classification_metrics.recall,
        false_negative_rate = classification_metrics.false_negative_rate,
        fbeta = classification_metrics.fbeta,
        fbeta_score = classification_metrics.fbeta,
        false_discovery_rate = classification_metrics.false_discovery_rate,
        fdr = classification_metrics.false_discovery_rate,
        fdr_score = classification_metrics.false_discovery_rate,
        false_omission_rate = classification_metrics.false_omission_rate,
        fom = classification_metrics.false_omission_rate,
        fnr = classification_metrics.false_negative_rate,
        ppv = classification_metrics.precision,
        positive_predictive_value = classification_metrics.precision,
        tnr = classification_metrics.specificity,
        true_negative_rate = classification_metrics.specificity,
        true_positive_rate = classification_metrics.recall,
        true_positive_rate_score = classification_metrics.recall,
        true_negative_rate_score = classification_metrics.specificity,
        sensitivity_score = classification_metrics.recall,
        false_positive_rate_score = classification_metrics.false_positive_rate,
        false_negative_rate_score = classification_metrics.false_negative_rate,
        negative_predictive_value_score = classification_metrics.negative_predictive_value,
        confusion_matrix = confusion_metrics.confusion_matrix,
        roc_auc = ranking_metrics.roc_auc, average_precision = ranking_metrics.average_precision,
        roc_curve = ranking_metrics.roc_curve, precision_recall_curve = ranking_metrics.precision_recall_curve, ndcg = ranking_metrics.ndcg, ndcg_score = ranking_metrics.ndcg, dcg = ranking_metrics.dcg, dcg_score = ranking_metrics.dcg,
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
        perplexity = text_metrics.perplexity, bleu = text_metrics.bleu, rouge = text_metrics.rouge,
        exact_match = text_metrics.exact_match, word_error_rate = text_metrics.word_error_rate,
        character_error_rate = text_metrics.character_error_rate,
        wer = text_metrics.word_error_rate, cer = text_metrics.character_error_rate,
        bleu_score = text_metrics.bleu, rouge_score = text_metrics.rouge,
        perplexity_score = text_metrics.perplexity, chrf = text_metrics.chrf, chrf_score = text_metrics.chrf,
        accuracy_score = classification_metrics.accuracy,
        categorical_accuracy = classification_metrics.accuracy,
        sparse_categorical_accuracy = classification_metrics.accuracy,
        precision_score = classification_metrics.precision,
        recall_score = classification_metrics.recall,
        f1_score = classification_metrics.f1,
        iou_score = classification_metrics.iou,
        balanced_accuracy_score = standard_metrics.balanced_accuracy,
        roc_auc_score = ranking_metrics.roc_auc,
        average_precision_score = ranking_metrics.average_precision, sensitivity = classification_metrics.recall,
        matthews_corrcoef_score = standard_metrics.matthews_corrcoef,
        cohen_kappa = agreement_metrics.cohen_kappa,
        cohen_kappa_score = agreement_metrics.cohen_kappa,
        brier_score = probabilistic_metrics.brier_score,
        brier_score_loss = probabilistic_metrics.brier_score,
        log_loss = probabilistic_metrics.log_loss,
        log_loss_score = probabilistic_metrics.log_loss,
        mean_absolute_error = regression_metrics.mean_absolute_error,
        mae = regression_metrics.mean_absolute_error,
        mean_squared_error = regression_metrics.mean_squared_error,
        mse = regression_metrics.mean_squared_error,
        root_mean_squared_error = regression_metrics.root_mean_squared_error,
        rmse = regression_metrics.root_mean_squared_error,
        r2_score = regression_metrics.r2_score,
        r2 = regression_metrics.r2_score,
        mean_absolute_percentage_error = regression_metrics.mean_absolute_percentage_error,
        mape = regression_metrics.mean_absolute_percentage_error,
        explained_variance_score = regression_metrics.explained_variance_score,
        evs = regression_metrics.explained_variance_score,
        median_absolute_error = regression_metrics.median_absolute_error,
        medae = regression_metrics.median_absolute_error,
        mean_squared_log_error = regression_metrics.mean_squared_log_error,
        msle = regression_metrics.mean_squared_log_error,
        root_mean_squared_log_error = regression_metrics.root_mean_squared_log_error,
        rmsle = regression_metrics.root_mean_squared_log_error,
        max_error = regression_metrics.max_error,
        maxerr = regression_metrics.max_error,
        hamming = hamming_metric,
        hamming_loss = hamming_metric,
        hamming_error = hamming_metric,
        error_rate = hamming_metric,
        misclassification_rate = hamming_metric,
        zero_one_loss = hamming_metric,
        multilabel_hamming = multilabel_metrics.multilabel_hamming, multilabel_fbeta = multilabel_metrics.multilabel_fbeta, multilabel_subset_accuracy = multilabel_metrics.multilabel_subset_accuracy, multilabel_confusion_matrix = multilabel_metrics.multilabel_confusion_matrix,
        dice = classification_metrics.f1, dice_score = classification_metrics.f1,
        dice_coefficient = classification_metrics.f1,
        jaccard = classification_metrics.iou, jaccard_score = classification_metrics.iou,
        jaccard_index = classification_metrics.iou,
        precision_recall_fscore_support = report_metrics.precision_recall_fscore_support,
        calibration_error_score = standard_metrics.calibration_error,
        top_k_accuracy = function(options)
            assert(type(options) == "table" and options.top_k ~= nil,
                "top_k_accuracy requires an options table with top_k")
            return classification_metrics.accuracy(options)
        end,
        top_k_accuracy_score = function(options)
            assert(type(options) == "table" and options.top_k ~= nil,
                "top_k_accuracy_score requires an options table with top_k")
            return classification_metrics.accuracy(options)
        end,
        top_k_categorical_accuracy = function(options)
            assert(type(options) == "table" and options.top_k ~= nil,
                "top_k_categorical_accuracy requires an options table with top_k")
            return classification_metrics.accuracy(options)
        end,
        sparse_top_k_categorical_accuracy = function(options)
            assert(type(options) == "table" and options.top_k ~= nil,
                "sparse_top_k_categorical_accuracy requires an options table with top_k")
            return classification_metrics.accuracy(options)
        end },
    cuda = { graph = require("snowmoon.jit.cuda_graph"), is_available = cuda.is_available, deterministic = precision.deterministic,
        Stream = streams.new, Event = streams.event, current_stream = streams.current, default_stream = streams.default,
        synchronize = streams.synchronize_device,
        is_deterministic = precision.is_deterministic },
    metal = { is_available = metal.is_available, synchronize = metal.synchronize, stats = metal.stats,
        set_memory_limit = metal.set_memory_limit },
    rocm = { is_available = rocm.is_available, synchronize = rocm.synchronize, stats = rocm.stats, info = rocm.info },
    memory = { stats = memory_stats, scope = memory.scope, empty_cache = empty_cache,
        set_limit = set_memory_limit, snapshot = memory_snapshot, reset_peak = memory_reset_peak },
})

require("snowmoon.testing.aliases")(api)

return api
