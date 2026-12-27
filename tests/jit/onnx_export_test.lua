-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local registry = require("snowmoon.ops.registry")
local files = require("snowmoon.core.checkpoint_file")
local bytes = require("snowmoon.core.tensor_bytes")

local device, directory = arg[1] or "cpu", arg[2]
local base = not directory and os.tmpname()
local path = directory and directory .. "/model.onnx" or base .. ".onnx"
local linear = sm.nn.Linear(3, 2, { seed = 7, device = device })
local relu = sm.nn.ReLU()
local function classify(_, features, bias)
    local output = relu(linear(features) + bias)
    local probabilities = sm.nn.softmax(output, 2)
    return probabilities, output:slice(1, 1, 2):transpose(1, 2):sum({ 2 }, true):reshape({ 2 })
end
local model = sm.nn.Module(classify):register_module("linear", linear):register_module("relu", relu)
local x = sm.tensor({ 1, -1, 2, 2, 0, 1, 0, 2, -1 }, { 3, 3 }, { device = device }):transpose(1, 2)
local bias = sm.tensor({ 0.25, -0.5 }, { 1, 2 }, { device = device })
local inputs = { x, bias }
local names = { input_names = { "features", "bias" }, output_names = { "probabilities", "hidden_sum" } }

local function read() return files.with_file(path, "rb", function(file) return file:read("*a") end) end

local ok, err = pcall(function()
    sm.export_onnx(path, model, inputs, names)
    local saved = read()
    assert(saved:find("MatMul", 1, true) and saved:find("Softmax", 1, true) and saved:find("features", 1, true))
    check.fails("already exists", function() sm.export_onnx(path, model, inputs) end)
    check.fails("reading tensor values", function()
        sm.export_onnx(path, function(value) return value + value:get(1, 1) end, { x }, { overwrite = true })
    end)
    check.fails("in-place", function()
        sm.export_onnx(path, function(value) return value:add_(1) end, { x }, { overwrite = true })
    end)
    check.fails("duplicate ONNX value name", function()
        sm.export_onnx(path, model, inputs, { overwrite = true, input_names = { "x", "x" } })
    end)
    check.fails("distinct tensor objects", function() sm.export_onnx(path, model, { x, x }, { overwrite = true }) end)
    assert(read() == saved, "a failed export replaced the existing model")
    names.overwrite = true
    sm.export_onnx(path, model, inputs, names)
    assert(read() == saved, "identical export changed the serialized graph")

    -- C2 movement/indexing composites and Pad/CumSum/Float64 export coverage.
    local vector = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device })
    local matrix = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device })
    local labels = sm.indices({ 1, 2, 3, 2 }, { 4 }, { device = device, dtype = "int64" })
    local sorted = sm.tensor({ 1, 2, 3, 4 }, { 4 }, { device = device })
    local indices = sm.indices({ 2, 1 }, { 2 }, { device = device, dtype = "int64" })
    local external_manifest = directory and {} or nil
    local function pack_results(...) return { n = select("#", ...), ... } end
    local function write_external(directory_path, value, prefix, index)
        local file_name = prefix .. index .. ".bin"
        files.with_file(directory_path .. "/" .. file_name, "wb", function(file) bytes.write(file, value) end)
        local shape = {}
        for axis, extent in ipairs(value:shape()) do shape[axis] = extent end
        return { file = file_name, dtype = value:dtype(), shape = shape }
    end
    local function assert_export(label, fn, examples, required, reference)
        sm.export_onnx(path, fn, examples, { overwrite = true })
        local serialized = read()
        for _, text in ipairs(required or {}) do
            assert(serialized:find(text, 1, true), label .. " ONNX missing " .. text)
        end
        sm.export_onnx(path, fn, examples, { overwrite = true })
        assert(read() == serialized, label .. " ONNX export was not deterministic")
        if external_manifest ~= nil then
            local slug = label:gsub("[^%w_.-]", "_")
            local model_file = slug .. ".onnx"
            sm.export_onnx(directory .. "/" .. model_file, fn, examples, { overwrite = true })
            local entry = { label = label, model = model_file, inputs = {}, outputs = {} }
            for index, value in ipairs(examples) do
                entry.inputs[index] = write_external(directory, value, slug .. "_input_", index)
            end
            local evaluate = reference or fn
            local results = sm.no_grad(function() return pack_results(evaluate(unpack(examples))) end)
            for index = 1, results.n do
                entry.outputs[index] = write_external(directory, results[index], slug .. "_output_", index)
            end
            external_manifest[#external_manifest + 1] = entry
        end
    end
    assert_export("tril", function(value) return sm.tril(value) end, { matrix }, { "Pad", "Concat" })
    assert_export("triu", function(value) return sm.triu(value) end, { matrix }, { "Pad", "Concat" })
    assert_export("roll", function(value) return sm.roll(value, 1, 1) end, { vector }, { "Concat" })
    assert_export("flip", function(value) return sm.flip(value, 1) end, { vector }, { "Concat" })
    assert_export("repeat_interleave", function(value) return sm.repeat_interleave(value, 2, 1) end,
        { vector }, { "Reshape", "Expand" })
    assert_export("index_select", function(value, ids) return sm.index_select(value, 1, ids) end,
        { matrix, indices }, { "GatherElements" })
    assert_export("pad", function(value) return value:pad({ { 0, 1 }, { 1, 0 } }, { value = 0 }) end,
        { matrix }, { "Pad" })
    assert_export("searchsorted", function(sequence, queries) return sm.searchsorted(sequence, queries) end,
        { sorted, sm.tensor({ 0.5, 2.5, 4.5 }, { 3 }, { device = device }) }, { "Less", "Cast" })
    assert_export("one_hot", function(value) return sm.one_hot(value, 4) end, { labels }, { "CumSum", "Equal" })
    local scatter_mask = sm.tensor({ 1, 0 }, { 2 }, { device = device, dtype = "bool" })
    local scatter_source = sm.tensor({ 9, 8, 7 }, { 3 }, { device = device })
    assert_export("masked_scatter", function(value, mask, source)
        return sm.masked_scatter(value, mask, source)
    end, { matrix, scatter_mask, scatter_source }, { "NonZero", "ScatterElements" })
    local scatter_mask_full = sm.tensor({ 0, 1, 1, 0 }, { 2, 2 }, { device = device, dtype = "bool" })
    assert_export("masked_scatter_float64", function(value, mask, source)
        return sm.masked_scatter(value, mask, source)
    end, { sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device, dtype = "float64" }),
        scatter_mask_full, sm.tensor({ 5, 6, 7, 8 }, { 2, 2 }, { device = device, dtype = "float64" }) },
        { "NonZero", "ScatterElements" })
    assert_export("float64", function(value) return value * 2 + 1 end,
        { sm.tensor({ 1, 2 }, { 2 }, { device = device, dtype = "float64" }) }, { "Mul", "Add" })
    assert_export("trig_onnx", function(value) return sm.sin(value) + sm.atan(value) end,
        { sm.tensor({ 0.2, -0.3 }, { 2 }, { device = device }) }, { "Sin", "Atan" })
    assert_export("erfc_onnx", function(value) return sm.erfc(value) end,
        { sm.tensor({ 0.2, 1.2 }, { 2 }, { device = device }) }, { "Erf", "Sub" })
    assert_export("exp2_onnx", function(value) return sm.exp2(value) end,
        { sm.tensor({ 1, 2 }, { 2 }, { device = device }) }, { "Pow" })
    assert_export("atan2_onnx", function(left, right) return sm.atan2(left, right) end,
        { sm.tensor({ 0.2, -0.5, 0.2, -0.5, 0, 0, 0, 2 }, { 8 }, { device = device }),
            sm.tensor({ 0.7, 0.3, -0.7, -0.3, 0, 1, -1, 1 }, { 8 }, { device = device }) },
        { "Atan", "Less", "Where" })
    assert_export("predicates_logaddexp_onnx", function(value, other)
        return value:isnan(), value:isinf(), value:isfinite(), sm.logaddexp(value, other)
    end, { sm.tensor({ 0.1, 0.5 }, { 2 }, { device = device }),
        sm.tensor({ 0.4, -0.2 }, { 2 }, { device = device }) },
        { "IsNaN", "IsInf", "Or", "Not", "Max", "Abs", "Exp", "Log" })
    assert_export("expm1_log1p_onnx", function(value)
        return sm.expm1(value) + sm.log1p(value)
    end, { sm.tensor({ 0.1, 0.5 }, { 2 }, { device = device }) }, { "Exp", "Sub", "Add", "Log" })
    assert_export("expm1_log1p_float64_onnx", function(value)
        return sm.expm1(value) * sm.log1p(value)
    end, { sm.tensor({ 0.1, 0.5 }, { 2 }, { device = device, dtype = "float64" }) },
        { "Exp", "Sub", "Add", "Log" })
    assert_export("fmax_fmin_onnx", function(left, right)
        return sm.fmax(left, right) + sm.fmin(left, right)
    end, { sm.tensor({ 1, 2 }, { 2 }, { device = device }),
        sm.tensor({ 2, 1 }, { 2 }, { device = device }) }, { "IsNaN", "Max", "Min", "Where" })
    assert_export("argmax_argmin_onnx", function(value)
        return value:argmax(2, false), value:argmin(1, true, "int32")
    end, { matrix }, { "ArgMax", "ArgMin", "Cast" })
    assert_export("argmax_argmin_flat_onnx", function(value)
        return value:argmax(), value:argmin()
    end, { matrix }, { "Reshape", "ArgMax", "ArgMin" })
    assert_export("all_any_onnx", function(value)
        local flags = value:gt(0)
        return flags:all(1, false), flags:any()
    end, { matrix }, { "Cast", "ReduceMin", "ReduceMax" })
    local zero_embedding = sm.nn.Embedding(3, 2, {
        weight = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 2 }, { device = device }), padding_index = 0,
    })
    assert_export("embedding_zero_padding_onnx", function(ids)
        return zero_embedding(ids)
    end, { sm.indices({ 0, 2, 1 }, { 3 }, { device = device }) },
        { "Gather", "Equal", "Where", "Unsqueeze" })
    assert_export("squeeze_unsqueeze_onnx", function(value)
        return value:unsqueeze(1), value:reshape({ 1, 2, 1, 2 }):squeeze(1),
            value:reshape({ 1, 2, 1, 2 }):squeeze()
    end, { matrix }, { "Unsqueeze", "Squeeze" })
    assert_export("cbrt_onnx", function(value)
        return sm.cbrt(value)
    end, { sm.tensor({ -8, -1, 0, 8 }, { 4 }, { device = device }) },
        { "Sign", "Abs", "Pow", "Mul" })
    local max_pool = sm.nn.MaxPool2d(2)
    local avg_pool = sm.nn.AvgPool2d(2)
    assert_export("pool2d_onnx", function(value)
        return max_pool(value), avg_pool(value)
    end, { sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 },
        { 1, 4, 4, 1 }, { device = device }) }, { "MaxPool", "AveragePool", "Transpose" })
    local max_pool3 = sm.nn.MaxPool3d(2)
    local avg_pool3 = sm.nn.AvgPool3d(2)
    local volume_values = {}
    for index = 1, 64 do volume_values[index] = index end
    assert_export("pool3d_onnx", function(value)
        return max_pool3(value), avg_pool3(value)
    end, { sm.tensor(volume_values, { 1, 4, 4, 4, 1 }, { device = device }) },
        { "MaxPool", "AveragePool", "Transpose" })
    assert_export("sinc_onnx", function(value)
        return sm.sinc(value)
    end, { sm.tensor({ -0.5, 0, 0.5 }, { 3 }, { device = device }) },
        { "Sin", "Div", "Equal", "Where" })
    assert_export("binary_cross_entropy_with_logits_onnx", function(logits, targets)
        return sm.nn.binary_cross_entropy_with_logits(logits, targets)
    end, { sm.tensor({ -0.5, 0.25, 1.5 }, { 3 }, { device = device }),
        sm.tensor({ 0, 1, 0.5 }, { 3 }, { device = device }) },
        { "Neg", "Softplus", "Sub", "Mul", "Add" })
    local image4 = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 },
        { 1, 4, 4, 1 }, { device = device })
    assert_export("adaptive_pool_onnx", function(value)
        return sm.nn.functional.adaptive_avg_pool2d(value, { 2, 2 }),
            sm.nn.functional.adaptive_max_pool2d(value, 1)
    end, { image4 }, { "AveragePool", "MaxPool", "Transpose" })
    assert_export("adaptive_pool_nondivisible_onnx", function(value)
        return sm.nn.functional.adaptive_avg_pool2d(value, { 3, 3 }),
            sm.nn.functional.adaptive_max_pool2d(value, { 3, 3 })
    end, { image4 }, { "Slice", "ReduceMean", "ReduceMax", "Concat" })
    assert_export("scatter_onnx", function(value, indices, updates)
        return sm.scatter(value, 2, indices, updates), sm.scatter_add(value, 2, indices, updates)
    end, { matrix, sm.indices({ 1, 2 }, { 1, 2 }, { device = device }),
        sm.tensor({ 5, 6 }, { 1, 2 }, { device = device }) },
        { "ScatterElements", "Sub", "reduction" })
    assert_export("pool1d_onnx", function(value)
        return sm.nn.functional.max_pool1d(value, 2)
    end, { sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 8, 1 }, { device = device }) },
        { "MaxPool", "Transpose" })
    local unfold = sm.nn.Unfold2d({ 2, 2 },
        { stride = { 2, 1 }, padding = { 1, 1 }, dilation = { 1, 2 } })
    assert_export("unfold2d_onnx", function(value)
        return unfold(value)
    end, { image4 }, { "Pad", "Slice", "Concat", "Unsqueeze" })
    local block_input_values = {}
    for index = 1, 24 do block_input_values[index] = index / 4 end
    local block_input = sm.tensor(block_input_values, { 2, 3, 4 }, { device = device })
    assert_export("topk_sort_onnx", function(value)
        return sm.topk(value, 2), sm.sort(value), sm.argsort(value)
    end, { block_input }, { "TopK", "Add", "Gather" })
    assert_export("kthvalue_onnx", function(value)
        return sm.kthvalue(value, 2, 3)
    end, { block_input }, { "TopK", "Add", "Gather" })
    local batch_norm = sm.nn.BatchNorm1d(4, { device = device })
    batch_norm:eval()
    local dropout_eval = sm.nn.Dropout(0.5)
    dropout_eval:eval()
    local encoder = sm.nn.TransformerEncoderLayer(4, 2, { device = device, seed = 101 })
    encoder:eval()
    assert_export("eval_modules_onnx", function(value)
        return batch_norm(value), dropout_eval(value), encoder(value)
    end, { block_input }, { "Mul", "Add" })
    local windowed_attention = sm.nn.Attention(4, { heads = 2, context = 3, window_size = 2, device = device, seed = 102 })
    assert_export("windowed_attention_onnx", function(value)
        return windowed_attention(value)
    end, { block_input }, { "Softmax", "MatMul" })
    assert_export("fold2d_onnx", function(value)
        return sm.nn.functional.fold2d(value, { 2, 2 }, { 2, 2 })
    end, { sm.tensor({ 1, 2, 3, 4 }, { 1, 1, 1, 2, 2, 1 }, { device = device }) },
        { "ScatterElements", "Slice", "Transpose" })
    local unfold1 = sm.nn.Unfold1d(2, { stride = 1 })
    local fold1 = sm.nn.Fold1d(4, 2, { stride = 1 })
    local signal = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 4, 2 }, { device = device })
    local signal_patches = sm.nn.unfold1d(signal, 2, { stride = 1 })
    assert_export("unfold1d_onnx", function(value)
        return unfold1(value)
    end, { signal }, { "Slice", "Concat", "Unsqueeze" })
    assert_export("fold1d_onnx", function(value)
        return fold1(value)
    end, { signal_patches }, { "ScatterElements", "Reshape", "Transpose" })
    local unfold3 = sm.nn.Unfold3d(2)
    local fold3 = sm.nn.Fold3d({ 2, 2, 2 }, 2)
    local volume_input = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 }, { device = device })
    local volume_patches = sm.nn.unfold3d(volume_input, 2)
    assert_export("unfold3d_onnx", function(value)
        return unfold3(value)
    end, { volume_input }, { "Slice", "Concat", "Unsqueeze" })
    assert_export("fold3d_onnx", function(value)
        return fold3(value)
    end, { volume_patches }, { "ScatterElements", "Reshape", "Transpose" })
    local diag_vector = sm.tensor({ 1, 2, 3 }, { 3 }, { device = device, dtype = "float64" })
    assert_export("diag_diag_embed_onnx", function(value)
        return sm.linalg.diag(value, 1), sm.linalg.diag_embed(value, { offset = -1 })
    end, { diag_vector }, { "Pad", "TopK", "Equal", "Mul" })
    local shuffle_input = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 },
        { 1, 2, 2, 4 }, { device = device })
    local pixel_shuffle = sm.nn.PixelShuffle(2)
    local pixel_unshuffle = sm.nn.PixelUnshuffle(2)
    local channel_shuffle = sm.nn.ChannelShuffle(2)
    assert_export("pixel_shuffle_onnx", function(value)
        return pixel_shuffle(value), pixel_unshuffle(value), channel_shuffle(value)
    end, { shuffle_input }, { "Reshape", "Transpose" })
    local group_norm = sm.nn.GroupNorm(4, { groups = 2, device = device })
    local instance_norm = sm.nn.InstanceNorm(4, { device = device })
    local rms_norm = sm.nn.RMSNorm(4, { device = device })
    local layer_norm = sm.nn.LayerNorm(4, { device = device })
    assert_export("norm_modules_onnx", function(value)
        return group_norm(value), instance_norm(value), rms_norm(value), layer_norm(value)
    end, { block_input }, { "Mul", "Add" })
    local recurrent_input = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 },
        { 1, 4, 3 }, { device = device })
    local lstm = sm.nn.LSTM(3, 5, { seed = 21, device = device })
    local gru = sm.nn.GRU(3, 5, { seed = 22, device = device })
    local rnn = sm.nn.RNN(3, 5, { seed = 23, device = device })
    local stacked = sm.nn.LSTM(3, 5, { seed = 24, device = device, num_layers = 2, bidirectional = true })
    assert_export("recurrent_sequence_onnx", function(value)
        local a = lstm(value)
        local b = gru(value)
        local c = rnn(value)
        local d = stacked(value)
        return a, b, c, d
    end, { recurrent_input }, { "MatMul", "Tanh", "Sigmoid", "Slice" })
    local hidden_state = sm.zeros({ 1, 5 }, { device = device })
    local cell_state = sm.zeros({ 1, 5 }, { device = device })
    assert_export("recurrent_state_onnx", function(value, hidden, cell)
        local output, next_hidden, next_cell = lstm(value, hidden, cell)
        return output, next_hidden, next_cell
    end, { recurrent_input, hidden_state, cell_state }, { "MatMul", "Tanh", "Sigmoid" })
    local lstm_cell = sm.nn.LSTMCell(3, 5, { seed = 25, device = device })
    local gru_cell = sm.nn.GRUCell(3, 5, { seed = 26, device = device })
    local rnn_cell = sm.nn.RNNCell(3, 5, { seed = 27, device = device })
    local cell_input = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, { device = device })
    assert_export("recurrent_cells_onnx", function(value)
        return lstm_cell(value), gru_cell(value), rnn_cell(value)
    end, { cell_input }, { "MatMul", "Tanh", "Sigmoid" })
    local conv_transpose = sm.nn.ConvTranspose2d(1, 2, 2, { device = device, seed = 103 })
    assert_export("convtranspose2d_onnx", function(value)
        return conv_transpose(value)
    end, { sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, { 1, 3, 3, 1 }, { device = device }) },
        { "ScatterElements", "MatMul" })
    local ceil_values = {}
    for index = 1, 25 do ceil_values[index] = index end
    local ceil_max = sm.nn.MaxPool2d(2, { stride = 2, ceil_mode = true })
    local ceil_avg = sm.nn.AvgPool2d(2, { stride = 2, ceil_mode = true })
    assert_export("pool2d_ceil_onnx", function(value)
        return ceil_max(value), ceil_avg(value)
    end, { sm.tensor(ceil_values, { 1, 5, 5, 1 }, { device = device }) },
        { "MaxPool", "AveragePool", "ceil_mode" })
    do
    local conv1_grouped = sm.nn.Conv1d(2, 4, 2, { stride = 2, padding = 1, dilation = 2, groups = 2,
        device = device, seed = 204 })
    assert_export("conv1d_grouped_options_onnx", function(value)
        return conv1_grouped(value)
    end, { sm.tensor({ 1, -2, 3, -4, 5, -6, 7, -8, 9, -10 }, { 1, 5, 2 }, { device = device }) },
        { "Pad", "Slice", "MatMul" })
    local conv_transpose1 = sm.nn.ConvTranspose1d(2, 2, 2, { stride = 2, padding = 1, output_padding = 1,
        groups = 2, device = device, seed = 205 })
    assert_export("convtranspose1d_options_onnx", function(value)
        return conv_transpose1(value)
    end, { sm.tensor({ 1, -2, 3, -4, 5, -6, 7, -8, 9, -10 }, { 1, 5, 2 }, { device = device }) },
        { "ScatterElements", "MatMul" })
    assert_export("convtranspose1d_output_size_onnx", function(value)
        return conv_transpose1(value, 8)
    end, { sm.tensor({ 1, -2, 3, -4, 5, -6, 7, -8, 9, -10 }, { 1, 5, 2 }, { device = device }) },
        { "ScatterElements", "MatMul" })
    assert_export("triangular_indices_constants_onnx", function(value)
        return sm.tril_indices(3, 3), sm.triu_indices(3, 3, { offset = 1 }), value
    end, { sm.tensor({ 1, 2 }, { 2 }, { device = device }) }, { "Identity" })
    end
    local conv1 = sm.nn.Conv1d(1, 2, 2, { device = device, seed = 104 })
    assert_export("conv1d_onnx", function(value)
        return conv1(value)
    end, { sm.tensor({ 1, 2, 3, 4 }, { 1, 4, 1 }, { device = device }) },
        { "Slice", "Concat", "MatMul" })
    local conv3 = sm.nn.Conv3d(1, 2, 2, { device = device, seed = 105 })
    local volume_values = {}
    for index = 1, 27 do volume_values[index] = index end
    assert_export("conv3d_onnx", function(value)
        return conv3(value)
    end, { sm.tensor(volume_values, { 1, 3, 3, 3, 1 }, { device = device }) },
        { "Slice", "Concat", "MatMul" })
    local conv_transpose3 = sm.nn.ConvTranspose3d(1, 2, 2, { device = device, seed = 106 })
    assert_export("convtranspose3d_onnx", function(value)
        return conv_transpose3(value)
    end, { sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 }, { device = device }) },
        { "ScatterElements", "Slice", "MatMul" })
    local bag_weight = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 2 }, { device = device })
    local bag_ids = sm.indices({ 1, 3, 2, 0 }, { 4 }, { device = device })
    local bag_offsets = sm.indices({ 0, 2, 3, 4 }, { 4 }, { device = device })
    local bag_samples = sm.tensor({ 0.5, -1, 2, 0 }, { 4 }, { device = device })
    assert_export("embedding_bag_onnx", function(weight, ids, offsets, samples)
        local mean = sm.nn.embedding_bag(weight, ids, offsets, { padding_index = 0, mode = "mean" })
        local weighted = sm.nn.embedding_bag(weight, ids, offsets, {
            padding_index = 0, mode = "sum", per_sample_weights = samples,
        })
        return mean, weighted
    end, { bag_weight, bag_ids, bag_offsets, bag_samples },
        { "Gather", "MatMul", "ReduceSum", "LessOrEqual", "Cast", "Where" })
    local nonzero_input = sm.tensor({ 0, 2, 0, 3, 0, 4 }, { 2, 3 }, { device = device })
    assert_export("nonzero_fixed_onnx", function(value)
        return sm.nonzero(value, { capacity = 3 })
    end, { nonzero_input }, { "NonZero", "Shape", "Pad", "Concat", "Reshape" })
    local resize_image = sm.tensor({ 1, 2, 3, 4 }, { 1, 2, 2, 1 }, { device = device })
    assert_export("resize2d_onnx", function(value)
        return sm.resize2d(value, { 3, 4 }, { align_corners = true }),
            sm.resize2d(value, { 3, 4 }, { mode = "nearest" })
    end, { resize_image }, { "GatherElements", "Mul", "Where" })
    local upsample = sm.nn.Upsample({ 3, 4 }, { mode = "nearest" })
    assert_export("upsample_onnx", function(value)
        return upsample(value)
    end, { resize_image }, { "GatherElements" })
    local bilinear_fixed = sm.nn.bilinear(sm.ones({ 2, 3 }, { device = device }),
        sm.ones({ 2, 4 }, { device = device }), sm.ones({ 5, 3, 4 }, { device = device }),
        sm.ones({ 5 }, { device = device }))
    assert_export("bilinear_onnx", function(first, second, weight, bias)
        return sm.nn.bilinear(first, second, weight, bias)
    end, { sm.ones({ 2, 3 }, { device = device }), sm.ones({ 2, 4 }, { device = device }),
        sm.ones({ 5, 3, 4 }, { device = device }), sm.ones({ 5 }, { device = device }) },
        { "MatMul", "Reshape", "Transpose" })
    assert_export("nonzero_fixed_empty_onnx", function(value)
        return sm.nonzero(value, { capacity = 0 })
    end, { nonzero_input }, { "NonZero", "Shape", "Slice" })
    assert_export("nonzero_fixed_scalar_onnx", function(value)
        return sm.nonzero(value, { capacity = 2 })
    end, { sm.tensor({ 3 }, {}, { device = device }) }, { "Equal", "Not", "Reshape" })
    local depth_input = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9 },
        { 1, 3, 3, 1 }, { device = device })
    local depth_weight = sm.ones({ 1, 3, 3, 1 }, { device = device })
    assert_export("depthwise2d_onnx", function(value, weight)
        return registry.call("depthwise2d", value, weight)
    end, { depth_input, depth_weight }, { "Conv", "Transpose", "group" },
    function(value, weight)
        return sm.nn.functional.conv2d(value, weight, nil,
            { groups = weight:shape()[1], padding = { 1, 1 } })
    end)
    local loss_logits = sm.tensor({ 1.2, -0.3, 0.4, -1, 0.5, 2 }, { 2, 3 }, { device = device })
    local loss_labels = sm.indices({ 1, 3 }, { 2 }, { device = device })
    local loss_ce = sm.nn.CrossEntropyLoss()
    local loss_nll = sm.nn.NLLLoss()
    local loss_multi = sm.nn.MultiMarginLoss()
    assert_export("losses_onnx", function(logits, labels)
        return loss_ce(logits, labels), loss_nll(logits, labels), loss_multi(logits, labels)
    end, { loss_logits, loss_labels }, { "GatherElements", "Reshape" })
    local ignore_labels = sm.indices({ 1, 3 }, { 2 }, { device = device })
    local loss_ce_ignore = sm.nn.CrossEntropyLoss({ ignore_index = 3 })
    local loss_nll_ignore = sm.nn.NLLLoss({ ignore_index = 3 })
    assert_export("loss_ignore_onnx", function(logits, labels)
        return loss_ce_ignore(logits, labels), loss_nll_ignore(logits, labels)
    end, { loss_logits, ignore_labels }, { "Equal", "Not", "Where" })
    local var_input = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, { device = device })
    assert_export("var_std_onnx", function(value)
        return value:var(2), value:std(2, true, 1), value:var({ 1, 2 }), value:std()
    end, { var_input }, { "ReduceMean", "ReduceSum", "Sqrt" })
    local cov_input = sm.tensor({ 1, 2, 3, 4, 5, 9 }, { 2, 3 }, { device = device, dtype = "float64" })
    local cov_weights = sm.indices({ 1, 2, 1 }, { 3 }, { device = device })
    assert_export("cov_corrcoef_onnx", function(value)
        return sm.cov(value), sm.corrcoef(value), sm.cov(value, { correction = 0 })
    end, { cov_input }, { "MatMul", "Sqrt" })
    assert_export("cov_weights_onnx", function(value, weights)
        return sm.cov(value, { fweights = weights })
    end, { cov_input, cov_weights }, { "Cast", "MatMul" })
    local embedding_ids = sm.indices({ 1, 2, 0 }, { 3 }, { device = device })
    local embedding_weight = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 3, 2 }, { device = device })
    assert_export("functional_embedding_onnx", function(ids, weight)
        return sm.nn.functional.embedding(ids, weight, { padding_index = 0 })
    end, { embedding_ids, embedding_weight }, { "Gather", "Equal", "Where" })

    local fold_image = sm.tensor({ 1, 2, 3, 4 }, { 1, 2, 2, 1 }, { device = device })
    local fold_patches = sm.tensor({ 1, 2, 3, 4 }, { 1, 1, 1, 2, 2, 1 }, { device = device })
    local fold_signal = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 1, 3, 2 }, { device = device })
    local fold_signal_patches = sm.tensor({ 1, 2, 3, 4, 3, 4, 5, 6, 5, 6, 1, 2 },
        { 1, 3, 2, 2 }, { device = device })
    local fold_volume = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 }, { device = device })
    local fold_volume_patches = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 },
        { 1, 1, 1, 1, 2, 2, 2, 1 }, { device = device })
    assert_export("functional_fold_unfold_onnx", function(image, patches, signal, signal_patches, volume, volume_patches)
        return sm.nn.unfold2d(image, { 2, 2 }), sm.nn.fold2d(patches, { 2, 2 }, { 2, 2 }),
            sm.nn.unfold1d(signal, 2), sm.nn.fold1d(signal_patches, 3, 2),
            sm.nn.unfold3d(volume, 2), sm.nn.fold3d(volume_patches, { 2, 2, 2 }, 2)
    end, { fold_image, fold_patches, fold_signal, fold_signal_patches, fold_volume, fold_volume_patches },
        { "Slice", "Concat", "ScatterElements" })

    local rope_positions = sm.indices({ 0, 1, 2, 3 }, { 4 }, { device = device })
    assert_export("rope_tables_onnx", function(positions)
        return sm.nn.rope_tables(positions, { dims = 4, base = 10000, device = device }),
            sm.nn.rope_tables(positions, { dims = 4, base = 10000, scaling_factor = 2, device = device }),
            sm.nn.rope_tables(positions, { dims = 4, base = 10000,
                scaling = { type = "yarn", factor = 2, original_max_position_embeddings = 16 }, device = device })
    end, { rope_positions }, { "Cos", "Sin", "MatMul" })
    local nd_input = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 },
        { 2, 3, 2 }, { device = device })
    local nd_indices = sm.indices({ 1, 2, 2, 3 }, { 2, 2 }, { device = device })
    local nd_updates = sm.tensor({ 20, 30, 40, 50 }, { 2, 2 }, { device = device })
    assert_export("gather_scatter_nd_onnx", function(value)
        return sm.gather_nd(value, nd_indices),
            sm.scatter_nd(value, nd_indices, nd_updates, { reduction = "add" })
    end, { nd_input }, { "Gather", "ScatterElements", "Cast" })
    local index_matrix = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, { device = device })
    local index_add_ids = sm.indices({ 2, 1 }, { 2 }, { device = device })
    local index_source = sm.tensor({ 10, 20, 30, 40, 50, 60 }, { 2, 3 }, { device = device })
    local index_copy_ids = sm.indices({ 1, 2 }, { 2 }, { device = device })
    local index_fill_ids = sm.indices({ 2 }, { 1 }, { device = device })
    assert_export("index_ops_onnx", function(value, add_ids, source, copy_ids, fill_ids)
        return sm.index_add(value, 1, add_ids, source),
            sm.index_copy(value, 1, copy_ids, source),
            sm.index_fill(value, 2, fill_ids, 0)
    end, { index_matrix, index_add_ids, index_source, index_copy_ids, index_fill_ids },
        { "ScatterElements", "Where", "Cast" })
    local fixed_bins = sm.indices({ 1, 3, 2, 1 }, { 4 }, { device = device })
    local fixed_weights = sm.tensor({ 0.5, 1.5, 2.5, 3.5 }, { 4 }, { device = device })
    assert_export("bincount_onnx", function(ids, weights)
        return sm.bincount(ids, { length = 5 }), sm.bincount(ids, { length = 5, weights = weights })
    end, { fixed_bins, fixed_weights }, { "CumSum", "Equal", "Cast", "ReduceSum" })
    local document_ids = sm.indices({ 1, 1, 0, 2, 1, 2, 0, 0 }, { 2, 4 }, { device = device })
    assert_export("document_mask_onnx", function(ids)
        return sm.data.document_mask(ids, { causal = true }),
            sm.data.document_mask(ids, { causal = false })
    end, { document_ids }, { "Equal", "Not", "And", "Cast" })
    local position_input = sm.indices({ 1, 3, 5, 7 }, { 4 }, { device = device })
    local position_mask = require("snowmoon.ops.composites.attention_position_mask")
    assert_export("position_mask_onnx", function(positions)
        return position_mask(positions, 3, 2, 4, 1)
    end, { position_input }, { "LessOrEqual", "And", "Cast" })

    local linalg_matrix = sm.tensor({ 4, 1, 2, 3 }, { 2, 2 }, { device = device, dtype = "float64" })
    local linalg_vector = sm.tensor({ 1, 2, 3 }, { 3 }, { device = device, dtype = "float64" })
    assert_export("linalg_composites_onnx", function(value, vector)
        return sm.linalg.det(value), sm.linalg.inv(value), sm.linalg.slogdet(value),
            sm.linalg.pinv(value), sm.linalg.matrix_rank(value), sm.linalg.trace(value),
            sm.linalg.matrix_norm(value), sm.linalg.vector_norm(vector),
            sm.linalg.cross(vector, vector), sm.linalg.diag(value)
    end, { linalg_matrix, linalg_vector }, { "MatMul", "Abs", "Log", "Sqrt" })
    assert_export("linalg_lu_qr_r_onnx", function(value)
        local pmat, lower, upper = sm.linalg.lu(value)
        local empty, rmat = sm.linalg.qr(value, { mode = "r" })
        return pmat, lower, upper, empty, rmat
    end, { linalg_matrix }, { "TopK", "Slice", "ArgMax" })
    local block_left = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device })
    local block_right = sm.tensor({ 5, 6 }, { 1, 2 }, { device = device })
    assert_export("block_diag_onnx", function(left, right)
        return sm.block_diag({ left, right })
    end, { block_left, block_right }, { "Concat", "Expand" })
    local matrix_exp_input = sm.tensor({ 0, 1, 0, 0 }, { 2, 2 }, { device = device, dtype = "float64" })
    assert_export("matrix_exp_explicit_onnx", function(value)
        return sm.linalg.matrix_exp(value, { scaling = 4, degree = 18 })
    end, { matrix_exp_input }, { "MatMul", "Mul", "Add" })
    local extreme_input = sm.tensor({ 1, 3, 2, 2, 0, 4 }, { 2, 3 }, { device = device })
    assert_export("cummax_cummin_onnx", function(value)
        local a, b = sm.cummax(value, 2)
        local c, d = sm.cummin(value, 2)
        return a, b, c, d
    end, { extreme_input }, { "Less", "Where", "Cast" })
    local spd_matrix = sm.tensor({ 4, 1, 1, 3 }, { 2, 2 }, { device = device, dtype = "float64" })
    local solve_rhs = sm.tensor({ 1, 2 }, { 2 }, { device = device, dtype = "float64" })
    assert_export("linalg_factorizations_onnx", function(value, rhs)
        return sm.linalg.qr(value), sm.linalg.qr(value, { mode = "complete" }),
            sm.linalg.cholesky(value), sm.linalg.solve(value, rhs), sm.linalg.lstsq(value, rhs)
    end, { spd_matrix, solve_rhs }, { "MatMul", "Sqrt", "Abs" })
    local inverse_lower = sm.linalg.cholesky(spd_matrix)
    local inverse_upper = sm.linalg.cholesky(spd_matrix, { upper = true })
    assert_export("cholesky_inverse_onnx", function(lower, upper)
        return sm.linalg.cholesky_inverse(lower), sm.linalg.cholesky_inverse(upper, { upper = true })
    end, { inverse_lower, inverse_upper }, { "TopK", "Gather", "MatMul" })
    assert_export("linalg_svd_eigh_cholesky_solve_onnx", function(value, rhs)
        local factor = sm.linalg.cholesky(value)
        return sm.linalg.svd(value), sm.linalg.eigh(value), sm.linalg.cholesky_solve(factor, rhs)
    end, { spd_matrix, solve_rhs }, { "TopK", "MatMul", "Div" })
    local full_linalg_matrix = sm.tensor({ 4, 1, 2, 3 }, { 2, 2 }, { device = device, dtype = "float64" })
    local linalg_rhs = sm.tensor({ 1, 2 }, { 2 }, { device = device, dtype = "float64" })
    assert_export("linalg_solve_cond_lu_onnx", function(value, rhs)
        local pmat, lower, upper = sm.linalg.lu(value)
        return sm.linalg.cond(value), sm.linalg.solve(value, rhs), sm.linalg.lstsq(value, rhs),
            sm.linalg.slogdet(value), sm.linalg.diagflat(rhs),
            sm.linalg.lu_solve(pmat, lower, upper, rhs)
    end, { full_linalg_matrix, linalg_rhs }, { "TopK", "MatMul", "Log" })
    local transformer_encoder_test = sm.nn.TransformerEncoderLayer(4, 2, { device = device, seed = 107 })
    local transformer_decoder_test = sm.nn.TransformerDecoderLayer(4, 2, { device = device, seed = 108 })
    transformer_encoder_test:eval()
    transformer_decoder_test:eval()
    assert_export("transformer_layers_onnx", function(target, memory)
        return transformer_encoder_test(target), transformer_decoder_test(target, memory)
    end, { block_input, block_input:clone() }, { "MatMul", "Softmax" })
    local softmax2_input = sm.tensor({
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    }, { 2, 2, 2, 2 }, { device = device })
    local softmax2_test = sm.nn.Softmax2d()
    local log_softmax2_test = sm.nn.LogSoftmax2d()
    local lp_pool2_test = sm.nn.LPPool2d(2, 2)
    local conv_transpose1_test = sm.nn.ConvTranspose1d(1, 2, 2, { device = device, seed = 109 })
    assert_export("remote_modules_onnx", function(image, logits)
        return softmax2_test(image), log_softmax2_test(image), lp_pool2_test(image),
            conv_transpose1_test(logits)
    end, { softmax2_input,
        sm.tensor({ 1, 2, 3, 4 }, { 1, 4, 1 }, { device = device }) },
        { "Exp", "Log", "Pow", "Transpose" })
    local pool1d_seq = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 8, 1 }, { device = device })
    local max_pool1 = sm.nn.MaxPool1d(2)
    local avg_pool1 = sm.nn.AvgPool1d(2)
    local adaptive_max1 = sm.nn.AdaptiveMaxPool1d(2)
    local adaptive_avg1 = sm.nn.AdaptiveAvgPool1d(2)
    assert_export("more_pooling_padding_onnx", function(value)
        return max_pool1(value), avg_pool1(value), adaptive_max1(value), adaptive_avg1(value)
    end, { pool1d_seq }, { "MaxPool", "AveragePool", "Transpose" })
    local lrn = sm.nn.LocalResponseNorm(2)
    local zero_pad3 = sm.nn.ZeroPad3d(1)
    local reflect_pad1 = sm.nn.ReflectionPad1d({ 1, 2 })
    assert_export("more_modules_onnx", function(sequence, image, volume)
        return lrn(image), zero_pad3(volume), reflect_pad1(sequence)
    end, { pool1d_seq, image4,
        sm.tensor(volume_values, { 1, 3, 3, 3, 1 }, { device = device }) },
        { "Pad", "Concat", "Slice" })
    local quant_weight = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, { device = device })
    local quant8 = sm.nn.quantize_linear(quant_weight, { bits = 8, device = device })
    local quant4 = sm.nn.quantize_linear(quant_weight, { bits = 4, device = device })
    assert_export("quantized_linear_onnx", function(value)
        return quant8(value), quant4(value)
    end, { sm.ones({ 1, 3 }, { device = device }) }, { "MatMul" })
    check.fails("ONNX quantized_linear requires constant packed weights and scales", function()
        sm.export_onnx(path, function(value, packed, scales)
            return registry.call("quantized_linear", value, packed, scales, 8, 3)
        end, { sm.ones({ 1, 3 }, { device = device }),
            sm.tensor({ 1, 2 }, { 2, 1 }, { device = device, dtype = "int32" }),
            sm.ones({ 2, 1 }, { device = device }) }, { overwrite = true })
    end)

    local sdpa_input = sm.tensor({ 0.1, -0.2, 0.3, 0.4, -0.5, 0.6 },
        { 1, 1, 3, 2 }, { device = device })
    assert_export("sdpa_onnx", function(value)
        return sm.nn.scaled_dot_product_attention(value, value, value, { causal = true })
    end, { sdpa_input }, { "Softmax", "MatMul" })
    assert_export("sdpa_float64_onnx", function(value)
        return sm.nn.scaled_dot_product_attention(value, value, value, { causal = true })
    end, { sdpa_input:cast("float64") }, { "MatMul", "Exp", "ReduceSum" })
    ;(function()
    local sdpa_q = sm.tensor({ 0.2, -0.1, 0.4, 0.3, 0.5, -0.2, 0.1, 0.6,
        0.7, 0.2, -0.3, 0.4, -0.5, 0.3, 0.2, -0.1, 0.6, 0.1, -0.4, 0.2, 0.3, 0.5, 0.1, -0.2 },
        { 1, 2, 4, 3 }, { device = device })
    local sdpa_k = sm.tensor({ 0.1, 0.3, -0.2, 0.4, 0.2, 0.5, -0.1, 0.6,
        0.3, -0.4, 0.2, 0.1 }, { 1, 1, 4, 3 }, { device = device })
    local sdpa_v = sm.tensor({ 0.5, -0.2, 0.1, 0.3, 0.4, 0.2, -0.3, 0.6,
        -0.1, 0.2, 0.5, 0.1 }, { 1, 1, 4, 3 }, { device = device })
    local sdpa_mask = sm.tensor({ 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0 },
        { 1, 1, 4, 4 }, { device = device })
    local sdpa_bias = sm.tensor({ 0.1, 0, -0.2, 0, 0, 0.2, 0, -0.1,
        0, -0.1, 0.3, 0, 0.1, 0, 0, 0.2, -0.1, 0, 0.2, 0, 0.1, -0.2, 0, 0.3,
        0, 0.1, -0.1, 0.2, 0.3, 0, -0.2, 0 }, { 1, 2, 4, 4 }, { device = device })
    assert_export("sdpa_masked_gqa_window_onnx", function(query, key, value, mask, bias)
        return sm.nn.scaled_dot_product_attention(query, key, value, {
            causal = true, scale = 0.75, window_size = 2, sink_tokens = 1,
            attention_mask = mask, bias = bias,
        })
    end, { sdpa_q, sdpa_k, sdpa_v, sdpa_mask, sdpa_bias }, { "MatMul", "Softmax" })
    end)()
    local cosine_a = sm.tensor({ 1, 2, 3, -1, 0.5, 2 }, { 2, 3 }, { device = device })
    local cosine_b = sm.tensor({ 0.5, -1, 2, 2, 1, -0.5 }, { 2, 3 }, { device = device })
    local cosine_target = sm.tensor({ 1, -1 }, { 2 }, { device = device })
    assert_export("cosine_embedding_onnx", function(first, second, target)
        return sm.nn.cosine_embedding_loss(first, second, target)
    end, { cosine_a, cosine_b, cosine_target }, { "Equal", "Where" })
    local constant_input = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device })
    assert_export("constant_construction_onnx", function(value)
        local identity = sm.linalg.eye(2, { device = device })
        local offset = sm.full({ 2, 2 }, 0.5, { device = device })
        local row = sm.arange(2, { device = device, dtype = "float32" }):reshape({ 1, 2 })
        return value:matmul(identity) + offset + row
    end, { constant_input }, { "MatMul", "Add" })
    local norm64_input = sm.tensor({
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    }, { 2, 2, 4 }, { device = device, dtype = "float64" })
    local layer_norm64 = sm.nn.LayerNorm(4, { device = device, dtype = "float64" })
    local group_norm64 = sm.nn.GroupNorm(4, { groups = 2, device = device, dtype = "float64" })
    local instance_norm64 = sm.nn.InstanceNorm(4, { device = device, dtype = "float64", affine = false })
    local batch_norm64 = sm.nn.BatchNorm(4, { device = device, dtype = "float64" }):eval()
    assert_export("float64_normalization_onnx", function(value)
        return layer_norm64(value), group_norm64(value), instance_norm64(value), batch_norm64(value)
    end, { norm64_input }, { "ReduceMean", "Sqrt" })
    local resize64_input = sm.tensor({ 1, 2, 3, 4 }, { 1, 2, 2, 1 },
        { device = device, dtype = "float64" })
    assert_export("float64_resize_onnx", function(value)
        return sm.nn.resize2d(value, { 3, 3 }, { align_corners = true })
    end, { resize64_input }, { "Gather", "Where" })
    local f64_options = { device = device, dtype = "float64", seed = 301 }
    local linear64 = sm.nn.Linear(2, 3, f64_options)
    local bilinear64 = sm.nn.Bilinear(2, 2, 3, f64_options)
    local f64_sequence = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 1, 3, 2 },
        { device = device, dtype = "float64" })
    local f64_sequence_second = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 1, 3, 2 },
        { device = device, dtype = "float64" })
    assert_export("float64_linear_bilinear_onnx", function(first, second)
        local linear_out = linear64(first)
        local bilinear_first = first:slice(3, 1, 2)
        local bilinear_second = second:slice(3, 1, 2)
        return linear_out, bilinear64(bilinear_first, bilinear_second)
    end, { f64_sequence, f64_sequence_second }, { "MatMul", "Add" })
    local embedding64 = sm.nn.Embedding(5, 3, {
        device = device, dtype = "float64", seed = 302,
        weight = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 },
            { 5, 3 }, { device = device, dtype = "float64" }),
    })
    assert_export("float64_embedding_onnx", function(ids)
        return embedding64(ids)
    end, { sm.indices({ 1, 3, 2, 5 }, { 2, 2 }, { device = device }) }, { "Gather" })
    local bag_weight64 = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 },
        { 4, 3 }, { device = device, dtype = "float64" })
    local bag64 = sm.nn.EmbeddingBag(4, 3, {
        device = device, dtype = "float64", seed = 303, weight = bag_weight64, padding_index = 0,
    })
    local weighted_bag64 = sm.nn.EmbeddingBag(4, 3, {
        device = device, dtype = "float64", seed = 304, weight = bag_weight64, padding_index = 0, mode = "sum",
    })
    local bag64_ids = sm.indices({ 1, 0, 3, 2, 4 }, { 5 }, { device = device })
    local bag64_offsets = sm.indices({ 0, 2, 5 }, { 3 }, { device = device })
    local bag64_samples = sm.tensor({ 1.5, -0.5, 2, 0.25, 0.75 }, { 5 },
        { device = device, dtype = "float64" })
    assert_export("float64_embedding_bag_onnx", function(ids, offsets, samples)
        return bag64(ids, offsets), weighted_bag64(ids, offsets, samples)
    end, { bag64_ids, bag64_offsets, bag64_samples }, { "Gather", "MatMul", "ReduceSum" })
    local conv1d64 = sm.nn.Conv1d(2, 2, 2, { device = device, dtype = "float64", seed = 305 })
    local conv2d64 = sm.nn.Conv2d(2, 2, 2, { device = device, dtype = "float64", seed = 306 })
    local conv3d64 = sm.nn.Conv3d(1, 2, 2, { device = device, dtype = "float64", seed = 307 })
    local transpose1d64 = sm.nn.ConvTranspose1d(2, 2, 2, { device = device, dtype = "float64", seed = 308 })
    local transpose2d64 = sm.nn.ConvTranspose2d(2, 2, 2, { device = device, dtype = "float64", seed = 309 })
    local transpose3d64 = sm.nn.ConvTranspose3d(1, 2, 2, { device = device, dtype = "float64", seed = 310 })
    local f64_image = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2 },
        { device = device, dtype = "float64" })
    local f64_volume = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 2, 2, 1 },
        { device = device, dtype = "float64" })
    assert_export("float64_convolution_onnx", function(sequence, image, volume)
        return conv1d64(sequence), conv2d64(image), conv3d64(volume),
            transpose1d64(sequence), transpose2d64(image), transpose3d64(volume)
    end, { f64_sequence, f64_image, f64_volume }, { "MatMul", "Reshape" })
    local max_pool64 = sm.nn.MaxPool2d(2)
    local avg_pool64 = sm.nn.AvgPool2d(2)
    local max_pool3d64 = sm.nn.MaxPool3d(2)
    local adaptive64 = sm.nn.AdaptiveAvgPool2d({ 1, 1 })
    local lp64 = sm.nn.LPPool2d(2, 2)
    local unfold64 = sm.nn.Unfold2d({ 2, 2 })
    local fold64 = sm.nn.Fold2d({ 2, 2 }, { 2, 2 })
    local f64_pool_image = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 },
        { 1, 4, 4, 1 }, { device = device, dtype = "float64" })
    local f64_patches = unfold64(f64_pool_image)
    assert_export("float64_pooling_windows_onnx", function(image, patches)
        return max_pool64(image), avg_pool64(image), adaptive64(image), lp64(image),
            max_pool3d64(f64_volume), unfold64(image), fold64(patches)
    end, { f64_pool_image, f64_patches }, { "MaxPool", "AveragePool", "Transpose" })
    local rnn64 = sm.nn.RNN(2, 3, { device = device, dtype = "float64", seed = 311 })
    local gru64 = sm.nn.GRU(2, 3, { device = device, dtype = "float64", seed = 312 })
    local lstm64 = sm.nn.LSTM(2, 3, { device = device, dtype = "float64", seed = 313 })
    assert_export("float64_recurrent_onnx", function(sequence)
        local rnn_out = rnn64(sequence)
        local gru_out = gru64(sequence)
        local lstm_out = lstm64(sequence)
        return rnn_out, gru_out, lstm_out
    end, { f64_sequence }, { "MatMul", "Tanh", "Sigmoid" })
    do
    local attention64 = sm.nn.Attention(4, { heads = 2, context = 4, device = device, dtype = "float64", seed = 321 })
    local dropout64 = sm.nn.Dropout(0.5, { seed = 322 }):eval()
    local attention64_input = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 4 },
        { device = device, dtype = "float64" })
    local attention64_mask = sm.tensor({ 0, 1, 0, 0 }, { 1, 2, 2 },
        { device = device, dtype = "float64" })
    assert_export("float64_attention_onnx", function(value, mask)
        return attention64(value, { attention_mask = mask }), dropout64(value)
    end, { attention64_input, attention64_mask }, { "MatMul" })
    local encoder64 = sm.nn.TransformerEncoderLayer(4, 2, { device = device, dtype = "float64", seed = 323, dropout = 0 })
    local decoder64 = sm.nn.TransformerDecoderLayer(4, 2, { device = device, dtype = "float64", seed = 324, dropout = 0 })
    local transformer64_target = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 2, 4 },
        { device = device, dtype = "float64" })
    assert_export("float64_transformer_onnx", function(source_value, target_value)
        return encoder64(source_value), decoder64(target_value, source_value)
    end, { attention64_input, transformer64_target }, { "MatMul" })
    local rope64_positions = sm.indices({ 0, 1 }, { 2 }, { device = device })
    local rope64_head = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 1, 2, 4 },
        { device = device, dtype = "float64" })
    assert_export("float64_rope_onnx", function(positions, head)
        local tables = sm.nn.rope_tables(positions, { dims = 4, base = 10000, device = device, dtype = "float64" })
        return tables, sm.nn.rope(head, { tables = tables })
    end, { rope64_positions, rope64_head }, { "Cos", "Sin", "MatMul" })
    local loss64_logits = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device, dtype = "float64" })
    local loss64_targets = sm.indices({ 1, 2 }, { 2 }, { device = device })
    local loss64_probabilities = sm.tensor({ 0.2, 0.8, 0.5, 0.5 }, { 2, 2 },
        { device = device, dtype = "float64" })
    assert_export("float64_losses_onnx", function(logits, targets, probabilities)
        return sm.nn.cross_entropy(logits, targets), sm.nn.nll_loss(logits, targets),
            sm.logsumexp(logits, 2), sm.nn.binary_cross_entropy_with_logits(logits, probabilities),
            sm.nn.huber_loss(logits, probabilities), sm.nn.mse_loss(logits, probabilities)
    end, { loss64_logits, loss64_targets, loss64_probabilities }, { "Neg", "Where" })
    local lora64_linear = sm.nn.Linear(2, 2, { device = device, dtype = "float64", seed = 325 })
    sm.nn.lora.attach(lora64_linear, { rank = 1, alpha = 1, seed = 326, dtype = "float64" })
    local lora64_input = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device, dtype = "float64" })
    assert_export("float64_lora_onnx", function(value)
        return lora64_linear(value)
    end, { lora64_input }, { "MatMul", "Add" })
    end
    do
        local ctc_logits = sm.tensor({ 0, 0, 0, 0, 0, 0 }, { 1, 3, 2 }, { device = device })
        assert_export("ctc_loss_onnx", function(logits)
            return sm.nn.ctc_loss(logits, { { 2 } })
        end, { ctc_logits }, { "Exp", "Add" })
        local ctc_length_logits = sm.tensor({
            0.5, -0.5, 1, 0.2, 0.1, -0.3, 0.7, 0.4, -0.1,
            0.3, 0.2, -0.4, -0.2, 0.9, 0.1, 0.6, -0.5, 0.2,
        }, { 1, 3, 6 }, { device = device })
        assert_export("ctc_loss_lengths_blank_onnx", function(logits)
            return sm.nn.ctc_loss(logits, { { 2 } }, { 2 }, 1)
        end, { ctc_length_logits }, {})
        local cdist_input = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 2, 2 }, { device = device })
        local cdist_second = sm.tensor({ 2, 1, 4, 3, 6, 5, 8, 7 }, { 2, 2, 2 }, { device = device })
        assert_export("cdist_p_modes_onnx", function(first, second)
            return sm.nn.cdist(first, second)
        end, { cdist_input, cdist_second }, { "Sub", "ReduceSum" })
        local gather_like = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, { device = device })
        local gather_indices = sm.indices({ 1, 2, 1, 2, 3, 1 }, { 2, 3 }, { device = device })
        assert_export("take_along_axis_onnx", function(value, index_tensor)
            return sm.take_along_axis(value, 2, index_tensor)
        end, { gather_like, gather_indices }, { "GatherElements" })
    end
    do
        local linalg_matrix = sm.tensor({ 3, 1, 1, 2 }, { 2, 2 }, { device = device, dtype = "float64" })
        local linalg_symmetric = sm.tensor({ 2, 1, 1, 2 }, { 2, 2 }, { device = device, dtype = "float64" })
        assert_export("linalg_values_onnx", function(matrix, symmetric)
            return sm.linalg.svdvals(matrix), sm.linalg.eigvalsh(symmetric),
                sm.linalg.matrix_rank(matrix), sm.linalg.cond(matrix),
                sm.linalg.matrix_norm(matrix, { ord = "nuc" })
        end, { linalg_matrix, linalg_symmetric }, {})
        local pad_image = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 },
            { 1, 2, 4, 2 }, { device = device })
        assert_export("pad_modes_onnx", function(value)
            return sm.nn.functional.pad(value, { 1, 1, 1, 1 }, { mode = "reflect" }),
                sm.nn.functional.pad(value, { 1, 1, 1, 1 }, { mode = "replicate" }),
                sm.nn.functional.pad(value, { 1, 1, 1, 1 }, { mode = "circular" })
        end, { pad_image }, {})
        local mask_values = sm.tensor({ 1, -2, 3, -4 }, { 2, 2 }, { device = device })
        local mask_bool = sm.tensor({ true, false, false, true }, { 2, 2 }, { device = device, dtype = "bool" })
        local outer_left = sm.tensor({ 2, 3 }, { 2 }, { device = device })
        local outer_right = sm.tensor({ 4, 5, 6 }, { 3 }, { device = device })
        assert_export("masked_fill_outer_meshgrid_onnx", function(values, mask, left, right)
            local grid_x, grid_y = sm.meshgrid(left, left)
            return sm.masked_fill(values, mask, 9), sm.outer(left, right), grid_x, grid_y
        end, { mask_values, mask_bool, outer_left, outer_right }, {})
    end
    do
        check.fails("output size would be non-positive", function()
            sm.export_onnx(path, function(value) return sm.nn.avg_pool1d(value, 3) end,
                { sm.ones({ 1, 1, 1 }, { device = device }) }, { overwrite = true })
        end)
        check.fails("channels must be divisible", function()
            sm.export_onnx(path, function(value) return sm.nn.pixel_shuffle(value, 2) end,
                { sm.ones({ 1, 2, 2, 3 }, { device = device }) }, { overwrite = true })
        end)
        check.fails("reading tensor values is unavailable", function()
            sm.export_onnx(path, function(value)
                return sm.allclose(value, value) and value or value * 2
            end, { sm.ones({ 2 }, { device = device }) }, { overwrite = true })
        end)
    end
    do
        local scan_input = sm.tensor({ 1, 3, 2, 5 }, { 2, 2 }, { device = device })
        assert_export("cum_extrema_scan_onnx", function(value)
            return sm.cummax(value, 2), sm.cummin(value, 2), sm.cumsum(value, 2), sm.logcumsumexp(value, 2)
        end, { scan_input }, {})
        assert_export("nan_movement_transforms_onnx", function(value)
            return sm.nan_to_num(value), sm.rot90(value, 1), sm.tile(value, { 2, 1 }),
                sm.movedim(value, 1, 2)
        end, { scan_input }, {})
        local linalg_spd = sm.tensor({ 4, 1, 1, 3 }, { 2, 2 }, { device = device, dtype = "float64" })
        local linalg_rhs = sm.tensor({ 1, 2 }, { 2 }, { device = device, dtype = "float64" })
        local linalg_lower = sm.tensor({ 2, 0, 1, 3 }, { 2, 2 }, { device = device, dtype = "float64" })
        assert_export("linalg_solve_decompose_onnx", function(value, rhs)
            return sm.linalg.solve(value, rhs), sm.linalg.inv(value), sm.linalg.cholesky(value),
                sm.linalg.cholesky_solve(value, rhs)
        end, { linalg_spd, linalg_rhs }, {})
        assert_export("linalg_triangular_lu_onnx", function(lower, rhs)
            return sm.linalg.solve_triangular(lower, rhs, { upper = false }), sm.linalg.lu(lower)
        end, { linalg_lower, linalg_rhs }, {})
        assert_export("matrix_power_exp_onnx", function(value)
            return sm.linalg.matrix_exp(value, { scaling = 2, degree = 8 }), sm.linalg.matrix_power(value, 2)
        end, { linalg_spd }, {})
    end

    do
        local volume_values = {}
        for index = 1, 27 do volume_values[index] = (index % 7 - 3) / 5 end
        local volume = sm.tensor(volume_values, { 1, 3, 3, 3, 1 }, { device = device })
        assert_export("average_pool3d_divisor_override_onnx", function(value)
            return sm.nn.functional.avg_pool3d(value, 2, { stride = 1, divisor_override = 5 })
        end, { volume }, { "ReduceSum", "Div" })
        assert_export("average_pool3d_divisor_override_ceil_onnx", function(value)
            return sm.nn.functional.avg_pool3d(value, 2, { stride = 2, ceil_mode = true, divisor_override = 5 })
        end, { volume }, { "Pad", "ReduceSum", "Div" })
        local partial = sm.arange(1, 25, { device = device, dtype = "float32" }):reshape({ 1, 2, 3, 4, 1 })
        assert_export("average_pool3d_ceil_partial_windows_onnx", function(value)
            return sm.nn.functional.avg_pool3d(value, 2, { stride = 2, ceil_mode = true }),
                sm.nn.functional.avg_pool3d(value, 3, { stride = 3, ceil_mode = true, count_include_pad = false }),
                sm.nn.functional.avg_pool3d(value, 3, { stride = 2, padding = 1, ceil_mode = true })
        end, { partial }, { "Pad", "ReduceSum", "Div" })
    end

    do
        local drop_input = sm.tensor({ 1, -2, 3, -4, 5, -6, 7, -8 }, { 2, 4 }, { device = device })
        local drop_key = sm.random.key(456789)
        assert_export("deterministic_dropout_onnx", function(value)
            return sm.nn.dropout(value, 0.5, 12345), sm.nn.dropout(value, 0.5, drop_key)
        end, { drop_input }, { "Mul" })
    end

    do
        local matrix = sm.tensor({ 4, 1, 1, 3 }, { 2, 2 }, { device = device, dtype = "float64" })
        local symmetric = sm.tensor({ 2, 1, 1, 2 }, { 2, 2 }, { device = device, dtype = "float64" })
        local vector = sm.tensor({ 1, 2 }, { 2 }, { device = device, dtype = "float64" })
        assert_export("linalg_full_decompositions_onnx", function(value, symmetric_value, vector_value)
            local u, singular, v = sm.linalg.svd(value)
            local eigenvalues, eigenvectors = sm.linalg.eigh(symmetric_value)
            local polar_u, polar_p = sm.linalg.polar(value)
            return u, singular, v, eigenvalues, eigenvectors, polar_u, polar_p,
                sm.linalg.vander(vector_value, { N = 3, increasing = true })
        end, { matrix, symmetric, vector }, {})
        assert_export("linalg_misc_onnx", function(value, vector_value)
            local sign, logabs = sm.linalg.slogdet(value)
            return sm.linalg.det(value), sign, logabs,
                sm.nn.functional.rms_norm(value, { normalized_shape = 2 })
        end, { matrix, vector }, {})
        local left = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, { device = device })
        local right = sm.tensor({ 2, 1, 4, 3, 6, 5 }, { 2, 3 }, { device = device })
        assert_export("similarity_distances_onnx", function(a, b)
            return sm.nn.functional.cosine_similarity(a, b, { axis = 2 }),
                sm.nn.functional.pairwise_distance(a, b, { p = 2 })
        end, { left, right }, {})
        local logits = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device, dtype = "float64" })
        local targets = sm.tensor({ 2, 1, 4, 3 }, { 2, 2 }, { device = device, dtype = "float64" })
        local variances = sm.tensor({ 1, 1, 1, 1 }, { 2, 2 }, { device = device, dtype = "float64" })
        local third = sm.tensor({ 0, 1, 2, 3 }, { 2, 2 }, { device = device, dtype = "float64" })
        assert_export("extra_losses_onnx", function(value, target, variance, negative)
            return sm.nn.gaussian_nll_loss(value, target, variance),
                sm.nn.kl_div(sm.nn.log_softmax(value, 2), sm.nn.softmax(target, 2)),
                sm.nn.triplet_margin_loss(value, target, negative)
        end, { logits, targets, variances, third }, {})
    end

    do
        local first = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device })
        local second = sm.tensor({ 1, 0, 0, 1 }, { 2, 2 }, { device = device })
        assert_export("einsum_onnx", function(left, right)
            return sm.einsum("ij,jk->ik", left, right)
        end, { first, second }, { "MatMul" })
        assert_export("multi_dot_orth_onnx", function(left, right)
            return sm.linalg.multi_dot({ left, right }), sm.linalg.orth(left)
        end, { first, second }, { "MatMul" })
        local sequence = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 1, 6, 1 }, { device = device })
        assert_export("pool1d_adaptive_onnx", function(value)
            return sm.nn.functional.max_pool1d(value, 2, { stride = 2 }),
                sm.nn.functional.avg_pool1d(value, 2, { stride = 2 })
        end, { sequence }, { "MaxPool", "AveragePool" })
        assert_export("adaptive_pool1d_onnx", function(value)
            return sm.nn.functional.adaptive_max_pool1d(value, 3),
                sm.nn.functional.adaptive_avg_pool1d(value, 3)
        end, { sequence }, {})
        local image = sm.tensor({ 1, 2, 3, 4 }, { 1, 2, 2, 1 }, { device = device })
        assert_export("geometric_padding_onnx", function(value)
            return sm.nn.ReflectionPad2d(1)(value), sm.nn.ReplicationPad2d(1)(value),
                sm.nn.CircularPad2d(1)(value)
        end, { image }, { "Slice" })
        local t5 = require("examples.t5.t5_model")
        local fixture = require("tests.fixtures.t5_reference")
        local t5_config = {}
        for key, value in pairs(fixture.config) do t5_config[key] = value end
        t5_config.dtype = "float32"
        local t5_model = t5.new(t5.config_from_hf(t5_config), device)
        local weights = {}
        for name, entry in pairs(fixture.tensors) do
            weights[name] = sm.tensor(entry.values, entry.shape, { device = device, dtype = "float32" })
        end
        t5.load_hf_weights(t5_model, weights)
        local source_ids = sm.indices(fixture.inputs.source_ids, { 1, 3 }, { device = device, dtype = "int64" })
        local decoder_ids = sm.indices(fixture.inputs.decoder_ids, { 1, 3 }, { device = device, dtype = "int64" })
        local mask = sm.tensor(fixture.inputs.attention_mask, { 1, 3 }, { device = device, dtype = "float32" })
        assert_export("t5_forward_onnx", function(source, decoder, encoder_mask)
            return t5_model(source, { decoder_input_ids = decoder, attention_mask = encoder_mask })
        end, { source_ids, decoder_ids, mask }, { "Gather", "MatMul", "Reshape" }, nil)
    end

    do
        local tensorinv_input = sm.tensor({
            4, 0, 0, 0, 0, 4, 0, 0, 0, 0, 4, 0, 0, 0, 0, 4,
        }, { 2, 2, 2, 2 }, { device = device, dtype = "float64" })
        local normalize_input = sm.tensor({ 3, 4 }, { 1, 2 }, { device = device, dtype = "float64" })
        assert_export("tensorinv_normalize_onnx", function(inverse_input, normalize_value)
            return sm.linalg.tensorinv(inverse_input), sm.nn.normalize(normalize_value, { axis = 2, p = 2 })
        end, { tensorinv_input, normalize_input }, {})
        assert_export("normalize_modes_onnx", function(normalize_value)
            return sm.nn.normalize(normalize_value, { axis = 2, p = 1 }),
                sm.nn.normalize(normalize_value, { axis = 2, p = math.huge }),
                sm.nn.functional.normalize(normalize_value, { axis = -1, p = 2, epsilon = 1e-6 })
        end, { normalize_input }, {})
        local softmax_axis_input = sm.tensor({ 1, 2, 3, 4, -1, 0, 2, -2, 1 }, { 1, 3, 3 },
            { device = device, dtype = "float64" })
        assert_export("softmax_axes_onnx", function(value)
            return sm.nn.softmax(value, 1), sm.nn.log_softmax(value, 2),
                sm.nn.functional.softmax(value, 3)
        end, { softmax_axis_input }, {})
        local channels_last = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, { 1, 3, 3, 1 },
            { device = device })
        assert_export("pad_constant_flat_onnx", function(value)
            local pad = sm.nn.functional.pad
            return pad(value, { 1, 1, 1, 1 }, { mode = "constant", value = 2 }),
                pad(value, { 0, 1, 1, 0 }, { mode = "constant", value = 0 })
        end, { channels_last }, {})
        local fused_features = sm.tensor({ 0.5, -1, 2, 0.25, 1.5 }, { 1, 5 }, { device = device })
        local fused_weight = sm.tensor({
            0.1, 0.2, 0.3, 0.4, 0.5, -0.5, 0.25, 0.75, -0.1, 0.2,
            0.3, -0.2, 0.1, 0.4, 0.6,
        }, { 3, 5 }, { device = device })
        local fused_bias = sm.tensor({ 0.5, -0.25, 0.75 }, { 3 }, { device = device })
        assert_export("gelu_linear_onnx", function(value, weight, bias)
            return sm.nn.functional.gelu_linear(value, weight, bias)
        end, { fused_features, fused_weight, fused_bias }, {})
        ;(function()
            local act_input = sm.tensor({ -2, -0.5, 0.25, 1.5 }, { 4 }, { device = device })
            assert_export("activation_options_onnx", function(value)
                local f = sm.nn.functional
                return f.leaky_relu(value, 0.2), f.elu(value, 0.7), f.celu(value, 0.7),
                    f.threshold(value, 0.3, -0.4), f.hardtanh(value, -1, 1),
                    f.softshrink(value, 0.2), f.hardshrink(value, 0.2), f.softplus(value)
            end, { act_input }, {})
        end)()
        ;(function()
            local left = sm.tensor({ 0.5, -0.5, 0.25, 0.75 }, { 2, 2 }, { device = device })
            local right = sm.tensor({ -0.25, 0.5, 1.0, -0.75 }, { 2, 2 }, { device = device })
            local target_vec = sm.tensor({ 1, -1 }, { 2 }, { device = device })
            local target_matrix = sm.tensor({ 1, -1, 1, -1 }, { 2, 2 }, { device = device })
            local count = sm.tensor({ 1, 2, 3, 4 }, { 4 }, { device = device })
            local target_v = sm.tensor({ 1, -1, 1, -1 }, { 4 }, { device = device })
            assert_export("ranking_extra_losses_onnx", function(a, b, tv, tm, v, tvfull)
                local f = sm.nn.functional
                return f.margin_ranking_loss(a, b, tm, { margin = 0.2 }),
                    f.hinge_embedding_loss(v, tvfull, { margin = 0.5 }),
                    f.poisson_nll_loss(v, v * 0 + 2, { log_input = false }),
                    f.cosine_embedding_loss(a, b, tv)
            end, { left, right, target_vec, target_matrix, count, target_v }, {})
        end)()
        ;(function()
            local source = sm.tensor({ 10, 20, 30, 40, 50, 60 }, { 2, 3 }, { device = device })
            local ids = sm.indices({ 1, 3, 2, 1 }, { 2, 2 }, { device = device, dtype = "int64" })
            local scatter_source = sm.tensor({ 1, 2 }, { 2, 1 }, { device = device })
            local select_ids = sm.indices({ 1, 2 }, { 2, 1 }, { device = device, dtype = "int64" })
            assert_export("negative_index_ops_onnx", function(value, indices, update, take_ids)
                return sm.index_select(value, -1, indices:select(1, 1)),
                    sm.gather(value, -1, take_ids),
                    sm.scatter(value, -1, select_ids, update),
                    sm.take_along_axis(value, -1, take_ids)
            end, { source, ids, scatter_source, select_ids }, {})
        end)()
        ;(function()
            local scan = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, { device = device })
            assert_export("negative_order_ops_onnx", function(value)
                local sorted, order = sm.sort(value, -1, { descending = true })
                local top = sm.topk(value, 2, -1)
                return sm.cumsum(value, -1), sorted, order, top
            end, { scan }, {})
        end)()
        ;(function()
            local left = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device })
            local vector = sm.tensor({ 1, 2, 3 }, { 3 }, { device = device })
            assert_export("kron_tensordot_onnx", function(a)
                return sm.kron(a, a), sm.tensordot(a, a, { { 1 }, { 1 } })
            end, { left }, {})
            assert_export("cross_onnx", function(v)
                return sm.linalg.cross(v, v)
            end, { vector }, {})
        end)()
        ;(function()
            local input = sm.tensor({ 0.2, 0.8, 0.4, 0.6 }, { 2, 2 }, { device = device })
            local multi_target = sm.indices({ 1, 2 }, { 2 }, { device = device, dtype = "int64" })
            local hinge_target = sm.tensor({ 1, -1, 1, -1 }, { 2, 2 }, { device = device })
            assert_export("multi_margin_loss_onnx", function(value, multi)
                return sm.nn.functional.multi_margin_loss(value, multi)
            end, { input, multi_target }, {})
            assert_export("hinge_loss_onnx", function(value, hinge)
                return sm.nn.functional.hinge_loss(value, hinge)
            end, { input, hinge_target }, {})
        end)()
        ;(function()
            local input = sm.tensor({ 1, 3, 2, 4, 0, 2 }, { 2, 3 }, { device = device })
            assert_export("logsumexp_scan_onnx", function(value)
                local f = sm.nn.functional
                return f.logsumexp(value, -1), f.logcumsumexp(value, -1)
            end, { input }, {})
        end)()
        ;(function()
            local input = sm.tensor({ -1, 0.5, 2 }, { 3 }, { device = device })
            assert_export("rrelu_eval_onnx", function(value)
                return sm.nn.functional.rrelu(value, { training = false, lower = 0.1, upper = 0.3 })
            end, { input }, {})
        end)()
        ;(function()
            local input = sm.tensor({ 1, 2, 3 }, { 3 }, { device = device })
            assert_export("diagflat_onnx", function(value)
                return sm.linalg.diagflat(value)
            end, { input }, {})
        end)()
        ;(function()
            local values = sm.tensor({ 0.25, 0.5, -0.25, 0.75 }, { 4 }, { device = device })
            assert_export("functional_trig_aliases_onnx", function(value)
                local f = sm.nn.functional
                return f.sin(value), f.cos(value), f.tan(value), f.asin(value), f.acos(value),
                    f.atan(value), f.atan2(value, value)
            end, { values }, {})
        end)()
        ;(function()
            local left = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device })
            local vector = sm.tensor({ 1, 2, 3 }, { 3 }, { device = device })
            assert_export("kron_tensordot_onnx", function(a)
                return sm.kron(a, a), sm.tensordot(a, a, { { 1 }, { 1 } })
            end, { left }, {})
            assert_export("cross_onnx", function(v)
                return sm.linalg.cross(v, v)
            end, { vector }, {})
        end)()
        ;(function()
            local input = sm.tensor({ 0.2, 0.8, 0.4, 0.6 }, { 2, 2 }, { device = device })
            local multi_target = sm.indices({ 1, 2 }, { 2 }, { device = device, dtype = "int64" })
            local hinge_target = sm.tensor({ 1, -1, 1, -1 }, { 2, 2 }, { device = device })
            assert_export("multi_margin_loss_onnx", function(value, multi)
                return sm.nn.functional.multi_margin_loss(value, multi)
            end, { input, multi_target }, {})
            assert_export("hinge_loss_onnx", function(value, hinge)
                return sm.nn.functional.hinge_loss(value, hinge)
            end, { input, hinge_target }, {})
        end)()
        ;(function()
            local input = sm.tensor({ 1, 3, 2, 4, 0, 2 }, { 2, 3 }, { device = device })
            assert_export("logsumexp_scan_onnx", function(value)
                local f = sm.nn.functional
                return f.logsumexp(value, -1), f.logcumsumexp(value, -1)
            end, { input }, {})
        end)()
        ;(function()
            local input = sm.tensor({ -1, 0.5, 2 }, { 3 }, { device = device })
            assert_export("rrelu_eval_onnx", function(value)
                return sm.nn.functional.rrelu(value, { training = false, lower = 0.1, upper = 0.3 })
            end, { input }, {})
        end)()
        ;(function()
            local input = sm.tensor({ 1, 2, 3 }, { 3 }, { device = device })
            assert_export("diagflat_onnx", function(value)
                return sm.linalg.diagflat(value)
            end, { input }, {})
        end)()
        ;(function()
            local values = sm.tensor({ 0.25, 0.5, -0.25, 0.75 }, { 4 }, { device = device })
            assert_export("functional_hyperbolic_aliases_onnx", function(value)
                local f = sm.nn.functional
                return f.sinh(value), f.cosh(value), f.asinh(value),
                    f.acosh(value + 2), f.atanh(value * 0.5)
            end, { values }, {})
        end)()
        ;(function()
            local values = sm.tensor({ 2, 8, 10, 100 }, { 4 }, { device = device })
            assert_export("functional_log_aliases_onnx", function(value)
                local f = sm.nn.functional
                return f.reciprocal(value), f.log2(value), f.log10(value)
            end, { values }, {})
        end)()
        ;(function()
            local left = sm.tensor({ 0.5, -0.25, 0.75, 1.25 }, { 4 }, { device = device })
            local right = sm.tensor({ 1.5, 0.25, 0.5, 2 }, { 4 }, { device = device })
            assert_export("functional_more_math_onnx", function(a, b)
                local f = sm.nn.functional
                return f.logaddexp(a, b), f.logaddexp2(a, b), f.hypot(a, b),
                    f.copysign(a, b), f.heaviside(a, 0.5), f.xlogy(a, b),
                    f.lerp(a, b, 0.25), f.logit(a)
            end, { left, right }, {})
        end)()
        ;(function()
            local predictions = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device })
            local targets = sm.tensor({ 2, 1, 1, 5 }, { 2, 2 }, { device = device })
            assert_export("regression_losses_onnx", function(prediction, target)
                local f = sm.nn.functional
                return f.mse_loss(prediction, target), f.l1_loss(prediction, target),
                    f.huber_loss(prediction, target), f.smooth_l1_loss(prediction, target),
                    f.soft_margin_loss(prediction, target)
            end, { predictions, targets }, {})
        end)()
        ;(function()
            local values = sm.tensor({ 0.5, -0.25, 0.75, 1.25 }, { 4 }, { device = device })
            assert_export("functional_math_aliases_onnx", function(value)
                local f = sm.nn.functional
                return f.expm1(value), f.log1p(value), f.exp2(value),
                    f.sinc(value), f.cbrt(value), f.erf(value), f.erfc(value)
            end, { values }, {})
        end)()
        ;(function()
            local negative_input = sm.tensor({ 1, 2, 3, 4, 0, -1, 3, 1, 2 }, { 1, 3, 3 },
                { device = device, dtype = "float64" })
            assert_export("softmax_negative_axis_onnx", function(value)
                return sm.nn.softmax(value, -1), sm.nn.log_softmax(value, -2)
            end, { negative_input }, {})
        end)()
        ;(function()
            local norm_input = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device })
            assert_export("matrix_norm_modes_onnx", function(value)
                local norm = sm.linalg.matrix_norm
                return norm(value, { ord = "fro" }), norm(value, { ord = 1 }),
                    norm(value, { ord = math.huge }), norm(value, { ord = 2 })
            end, { norm_input }, {})
        end)()
        ;(function()
            local sort_input = sm.tensor({ 1, 3, 2, 5, 4, 0 }, { 2, 3 }, { device = device })
            assert_export("sort_argsort_onnx", function(value)
                local sorted = sm.sort(value, 2, { descending = true })
                return sorted, sm.argsort(value, 2, { descending = true })
            end, { sort_input }, {})
        end)()
        ;(function()
            local axis_input = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, { 3, 3 }, { device = device })
            assert_export("negative_axis_reductions_onnx", function(value)
                return sm.nn.functional.softmin(value, -1), sm.logsumexp(value, -1, true)
            end, { axis_input }, {})
        end)()
        ;(function()
            local matrix = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device })
            local vector = sm.tensor({ 1, -1 }, { 2 }, { device = device })
            local batched = sm.stack({ matrix, matrix }, 1)
            local container = sm.ones({ 2, 2, 2 }, { device = device })
            assert_export("functional_linear_aliases_onnx", function(m, v, b, c)
                local f = sm.nn.functional
                return f.mm(m, m), f.mv(m, v), f.bmm(b, b),
                    f.addmm(m, m, m), f.addmv(v, m, v), f.addbmm(c, b, b),
                    f.inner(m, m), f.ger(v, v), f.addr(m, v, v)
            end, { matrix, vector, batched, container }, {})
        end)()
        ;(function()
            local first = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device })
            local second = sm.tensor({ 5, 6, 7, 8 }, { 2, 2 }, { device = device })
            assert_export("vecdot_inner_ger_onnx", function(a, b)
                local f = sm.nn.functional
                return sm.linalg.vecdot(a, b), sm.linalg.vecdot(a, b, { axis = 1 }),
                    f.inner(a, b), f.ger(a:select(1, 1), b:select(1, 1)),
                    f.mm(a, b)
            end, { first, second }, {})
        end)()
        ;(function()
            local distance_points = sm.tensor({ 0, 0, 3, 4, 0, 0 }, { 3, 2 }, { device = device })
            local batch_container = sm.tensor({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 2, 2 }, { device = device })
            local batch_left = sm.ones({ 2, 2, 3 }, { device = device })
            local batch_right = sm.ones({ 2, 3, 2 }, { device = device })
            assert_export("functional_extra_linear_onnx", function(points, container, left, right)
                local f = sm.nn.functional
                return f.pdist(points), f.pdist(points, { p = 1 }),
                    f.pdist(points, { p = math.huge }),
                    f.baddbmm(container, left, right, { beta = 2, alpha = 0.5 })
            end, { distance_points, batch_container, batch_left, batch_right }, {})
        end)()
        local sequence = sm.tensor({ 1, 2, 3 }, { 1, 3, 1 }, { device = device })
        assert_export("padding_1d_onnx", function(value)
            return sm.nn.ReflectionPad1d(1)(value), sm.nn.ReplicationPad1d(1)(value),
                sm.nn.CircularPad1d(1)(value)
        end, { sequence }, { "Slice" })
        local neox = require("examples.gpt_neox.gpt_neox_model")
        local fixture = require("tests.fixtures.gpt_neox_reference")
        local neox_config = {}
        for key, value in pairs(fixture.config) do neox_config[key] = value end
        neox_config.dtype = "float32"
        local neox_model = neox.new(neox.config_from_hf(neox_config), device)
        local weights = {}
        for name, entry in pairs(fixture.tensors) do
            weights[name] = sm.tensor(entry.values, entry.shape, { device = device, dtype = "float32" })
        end
        neox.load_hf_weights(neox_model, weights)
        local ids = sm.indices(fixture.inputs.ids, { 1, 4 }, { device = device, dtype = "int64" })
        local mask = sm.tensor(fixture.inputs.attention_mask, { 1, 4 }, { device = device, dtype = "float32" })
        assert_export("gpt_neox_forward_onnx", function(input_ids, attention_mask)
            return neox_model(input_ids, { attention_mask = attention_mask })
        end, { ids, mask }, { "MatMul", "Gather" }, nil)
    end

    do
        local values = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, { device = device })
        assert_export("split_unbind_outputs_onnx", function(value)
            local chunks = value:chunk(2, 2)
            local split = value:split({ 1, 1 }, 2)
            local rows = value:unbind(1)
            return chunks[1], chunks[2], split[1], split[2], rows[1], rows[2]
        end, { values }, {})
    end

    (function()
        local misc = sm.tensor({ -2, -0.5, 0.5, 2, 1.25, -1.75, 3, 0.25 }, { 2, 4 }, { device = device })
        local misc2 = sm.tensor({ 3, 1.5, 2, 0.75, -1, 2.5, 0.5, 4 }, { 2, 4 }, { device = device })
        assert_export("arithmetic_misc_onnx", function(value)
            return sm.remainder(value, 1.5), sm.fmod(value, 1.5), sm.floor_divide(value, 1.5)
        end, { misc }, {})
        assert_export("inf_nan_transforms_onnx", function(value)
            return sm.isposinf(value), sm.isneginf(value),
                sm.nan_to_num(value, { nan = 0, posinf = 1, neginf = -1 })
        end, { misc }, {})
        assert_export("cumprod_diff_onnx", function(value)
            return sm.cumprod(value, 2), sm.diff(value)
        end, { misc }, {})
        assert_export("hypot_onnx", function(left, right)
            return sm.hypot(left, right)
        end, { misc, misc2 }, {})
        assert_export("median_quantile_onnx", function(value)
            return sm.median(value, 2), sm.quantile(value, 0.25, { axis = 2 }), sm.median(value)
        end, { misc }, { "TopK", "Gather" })
        assert_export("tile_onnx", function(value)
            return sm.tile(value, { 2, 2 })
        end, { misc }, {})
        assert_export("nan_reduction_onnx", function(value)
            return sm.nanprod(value, 2), sm.nanmean(value, 2), sm.nansum(value, 2)
        end, { misc }, {})
        assert_export("softmin_softshrink_onnx", function(value)
            return sm.nn.functional.softmin(value, 2), sm.nn.functional.softshrink(value)
        end, { misc }, {})
        local lrn_input = sm.ones({ 1, 2, 2, 2 }, { device = device })
        local square = sm.tensor({ 2, 1, 1, 3 }, { 2, 2 }, { device = device })
        assert_export("lrn_rank_onnx", function(value, matrix_value)
            return sm.nn.local_response_norm(value, { size = 2 }), sm.linalg.matrix_rank(matrix_value)
        end, { lrn_input, square }, {})
        assert_export("qr_onnx", function(matrix_value)
            local q = sm.linalg.qr(matrix_value)
            return q
        end, { square }, {})
        local activation_input = sm.tensor({ -1.2, -0.4, 0, 0.4, 1.2 }, { 5 }, { device = device })
        assert_export("activation_extras_onnx", function(value)
            local f = sm.nn.functional
            return f.celu(value), f.selu(value), f.softsign(value), f.hardsigmoid(value),
                f.hardswish(value), f.mish(value), f.tanhshrink(value), f.softplus(value),
                f.softshrink(value), f.hardshrink(value), f.relu6(value)
        end, { activation_input }, {})
        local image = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 1, 1, 2, 3 }, { device = device })
        assert_export("resize_interpolate_onnx", function(value)
            return sm.nn.functional.interpolate(value, { 3, 4 }, { mode = "nearest" }),
                sm.nn.functional.interpolate(value, { 3, 4 }, { mode = "bilinear", align_corners = false })
        end, { image }, {})
        local upper = sm.tensor({ 2, 1, 0, 3 }, { 2, 2 }, { device = device })
        local positive = sm.tensor({ 4, 1, 1, 3 }, { 2, 2 }, { device = device })
        local rhs_vector = sm.tensor({ 1, 2 }, { 2 }, { device = device })
        assert_export("solve_variants_onnx", function(matrix_value, positive_value, rhs)
            local p, l, u = sm.linalg.lu(matrix_value)
            return sm.linalg.solve_triangular(matrix_value, rhs, { upper = true }),
                sm.linalg.cholesky_solve(positive_value, rhs),
                sm.linalg.lu_solve(p, l, u, rhs)
        end, { upper, positive, rhs_vector }, {})
    end)()

    ;(function()
        local vit = require("examples.vit.vit_model")
        local vit_fixture = require("tests.fixtures.vit_reference")
        local vit_config = {}
        for key, value in pairs(vit_fixture.config) do vit_config[key] = value end
        vit_config.dtype = "float32"
        local vit_base = vit.new(vit.config_from_hf(vit_config), device)
        local base_tensors = {}
        for key, entry in pairs(vit_fixture.base_tensors) do
            base_tensors[key] = sm.tensor(entry.values, entry.shape, { device = device, dtype = "float32" })
        end
        vit.load_hf_weights(vit_base, base_tensors)
        local vit_pixels = sm.tensor(vit_fixture.inputs.pixel_values.values,
            vit_fixture.inputs.pixel_values.shape, { device = device, dtype = "float32" })
        assert_export("vit_base_onnx", function(pixels) return vit_base(pixels) end, { vit_pixels }, {})
        local vit_classifier = vit.new_for_image_classification(vit.config_from_hf(vit_config), device)
        local classifier_tensors = {}
        for key, entry in pairs(vit_fixture.classifier_tensors) do
            classifier_tensors[key] = sm.tensor(entry.values, entry.shape, { device = device, dtype = "float32" })
        end
        vit.load_hf_weights(vit_classifier, classifier_tensors)
        assert_export("vit_classifier_onnx", function(pixels) return vit_classifier(pixels) end, { vit_pixels }, {})

        local bloom = require("examples.bloom.bloom_model")
        local bloom_fixture = require("tests.fixtures.bloom_reference")
        local bloom_config = {}
        for key, value in pairs(bloom_fixture.config) do bloom_config[key] = value end
        bloom_config.dtype = "float32"
        local bloom_model = bloom.new(bloom.config_from_hf(bloom_config), device)
        local bloom_tensors = {}
        for key, entry in pairs(bloom_fixture.tensors) do
            bloom_tensors[key] = sm.tensor(entry.values, entry.shape, { device = device, dtype = "float32" })
        end
        bloom.load_hf_weights(bloom_model, bloom_tensors)
        local bloom_ids = sm.indices(bloom_fixture.inputs.ids, { 1, 4 }, { device = device, dtype = "int64" })
        local bloom_mask = sm.tensor(bloom_fixture.inputs.attention_mask, { 1, 4 },
            { device = device, dtype = "float32" })
        assert_export("bloom_forward_onnx", function(ids, mask)
            return bloom_model(ids, { attention_mask = mask })
        end, { bloom_ids, bloom_mask }, {})

        local falcon = require("examples.falcon.falcon_model")
        local falcon_fixtures = require("tests.fixtures.falcon_reference")
        for _, name in ipairs({ "rotary", "alibi" }) do
            local fixture = falcon_fixtures[name]
            local config = {}
            for key, value in pairs(fixture.config) do config[key] = value end
            config.dtype = "float32"
            local model = falcon.new(falcon.config_from_hf(config), device)
            local tensors = {}
            for key, entry in pairs(fixture.tensors) do
                tensors[key] = sm.tensor(entry.values, entry.shape, { device = device, dtype = "float32" })
            end
            falcon.load_hf_weights(model, tensors)
            local ids = sm.indices(fixture.inputs.ids, { 1, 4 }, { device = device, dtype = "int64" })
            local mask = sm.tensor(fixture.inputs.attention_mask, { 1, 4 },
                { device = device, dtype = "float32" })
            assert_export("falcon_" .. name .. "_onnx", function(input_ids, attention_mask)
                return model(input_ids, { attention_mask = attention_mask })
            end, { ids, mask }, {})
        end
    end)()

    local gpt2 = require("examples.gpt2.gpt2_model")
    local gpt2_model = gpt2.new(gpt2.config_from_hf({
        model_type = "gpt2", vocab_size = 16, n_positions = 8, n_embd = 8, n_layer = 1,
        n_head = 2, n_inner = 16, activation_function = "gelu_new", layer_norm_epsilon = 1e-5,
        tie_word_embeddings = false, seed = 29,
    }), device)
    local gpt2_ids = sm.indices({ 1, 2, 3, 4 }, { 1, 4 }, { device = device })
    assert_export("tiny_gpt2_onnx", function(ids)
        return gpt2_model(ids)
    end, { gpt2_ids }, { "MatMul", "Softmax" })

    local gpt = require("examples.tinystories.gpt_neo")
    local neo = gpt.new({
        vocab_size = 16, hidden_size = 8, num_heads = 2, num_layers = 1,
        max_positions = 8, window_size = 4, context = 8, intermediate_size = 16,
        dtype = "float32", seed = 17,
    }, device)
    local neo_ids = sm.indices({ 1, 2, 3, 4 }, { 1, 4 }, { device = device })
    assert_export("tiny_gpt_neo_onnx", function(ids)
        return neo(ids)
    end, { neo_ids }, { "MatMul", "Softmax" })

    local llama = require("examples.llama.llama_model")
    local llama_model = llama.new(llama.config_from_hf({
        model_type = "llama", vocab_size = 16, hidden_size = 8, num_attention_heads = 2,
        num_key_value_heads = 1, head_dim = 4, intermediate_size = 16, num_hidden_layers = 1,
        max_position_embeddings = 8, context = 8, rms_norm_eps = 1e-5, rope_theta = 10000,
        tie_word_embeddings = false, dtype = "float32", seed = 17,
    }), device)
    local llama_ids = sm.indices({ 1, 2, 3, 4 }, { 1, 4 }, { device = device })
    assert_export("tiny_llama_onnx", function(ids)
        return llama_model(ids)
    end, { llama_ids }, { "MatMul", "Softmax" })
    local llama_positions = sm.indices({ 1, 2, 3, 4 }, { 1, 4 }, { device = device })
    assert_export("tiny_llama_positions_onnx", function(ids, positions)
        return llama_model(ids, { position_ids = positions })
    end, { llama_ids, llama_positions }, { "Cos", "Sin", "MatMul" })

    if directory then
        local outputs = { sm.no_grad(model.forward, model, x, bias) }
        for _, group in ipairs({ { "input", inputs }, { "output", outputs } }) do
            for i, value in ipairs(group[2]) do
                files.with_file(directory .. "/" .. group[1] .. i .. ".bin", "wb", function(file) bytes.write(file, value) end)
            end
        end
        files.with_file(directory .. "/manifest.json", "wb", function(file)
            assert(file:write(sm.json.encode(external_manifest)))
        end)
    end
end)
if base then os.remove(path); os.remove(base) end
assert(ok, err)
print("PASS " .. device .. " ONNX metadata, deterministic export, embedded parameters, C2/composite ops, float64, and atomic write rejection")
