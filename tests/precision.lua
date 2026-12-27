-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local precision = require("snowmoon.core.precision")
local cuda_matmul = require("snowmoon.backend.cuda.matmul")

local device = assert(arg[1], "expected cpu or cuda")
assert(precision.get("matmul") == "float32" and precision.get("autocast") == "float32")
local first, second = sm.matmul_precision("float32", function(a, b) return a, b end, nil, 7)
assert(first == nil and second == 7)
check.fails("expected float32 or bfloat16", function() sm.autocast("unknown", function() end) end)
local activations = { activations = "bfloat16" }
check.fails("unknown autocast option", function() sm.autocast({ activation = "bfloat16" }, function() end) end)
check.fails("expected float32, bfloat16, or float16 activation storage", function() sm.autocast({}, function() end) end)
sm.autocast(activations, function()
    assert(precision.get("activations") == "bfloat16" and precision.get("matmul") == "float32")
    local child = coroutine.create(function() assert(precision.get("activations") == "float32") end)
    assert(coroutine.resume(child))
    check.fails("test failure", function()
        sm.autocast("float32", function()
            assert(precision.get("activations") == "float32")
            error("test failure")
        end)
    end)
    assert(precision.get("activations") == "bfloat16")
end)
assert(precision.get("activations") == "float32")

local function test_activation_policy()
    local sample_options = { device = device }
    local input = sm.full({ 4, 8 }, 0.275, sample_options):requires_grad_()
    local layer = sm.nn.Linear(8, 8, 41, device)
    local function model(x)
        return sm.nn.silu(layer(x))
    end
    local function packed(x)
        return sm.autocast(activations, model, x)
    end
    local actual = packed(input)
    if device == "cpu" then
        assert(actual:dtype() == "float32")
        return
    end

    local projection = sm.autocast(activations, function() return layer(input) end)
    local expected_projection = layer(input):cast("bfloat16")
    local expected = sm.nn.silu(expected_projection:cast("float32")):cast("bfloat16")
    check.tensor(projection, { 4, 8 }, expected_projection:to_table({ flat = true }), 0)
    assert(actual:dtype() == "bfloat16")
    check.tensor(actual, { 4, 8 }, expected:to_table({ flat = true }), 0)
    local gelu, allocations = check.allocations(sm.autocast, activations, sm.nn.gelu, projection, "none")
    assert(gelu:dtype() == "bfloat16" and allocations == 1)
    local gelu_expected = sm.nn.gelu(projection:cast("float32"), "none"):cast("bfloat16")
    check.tensor(gelu, { 4, 8 }, gelu_expected:to_table({ flat = true }), 0)
    local stats, sum = sm.autocast(activations, function() return projection:var(), projection:sum() end)
    assert(stats:dtype() == "float32" and sum:dtype() == "float32")
    assert(sm.autocast(activations, function()
        return sm.nn.Linear(8, 8, 41, device, false)(input)
    end):dtype() == "bfloat16")

    local gradient = sm.ones({ 4, 8 }, sample_options)
    actual:backward(gradient)
    local input_grad, weight_grad, bias_grad = input.grad, layer.weight.grad, layer.bias.grad
    assert(input_grad:dtype() == "float32" and weight_grad:dtype() == "float32" and bias_grad:dtype() == "float32")
    input:zero_grad()
    layer.weight:zero_grad()
    layer.bias:zero_grad()
    expected:backward(gradient)
    check.tensor(input.grad, { 4, 8 }, input_grad:to_table({ flat = true }), 0)
    check.tensor(layer.weight.grad, { 8, 8 }, weight_grad:to_table({ flat = true }), 0)
    check.tensor(layer.bias.grad, { 8 }, bias_grad:to_table({ flat = true }), 0)
    local optimizer = sm.optim.AdamW(layer:parameters())
    optimizer:step()
    assert(optimizer:state_dict().states[1].first:dtype() == "float32")

    do
        local bn_input = sm.full({ 4, 8 }, 0.3, sample_options):requires_grad_()
        local norm = sm.nn.BatchNorm(8, { device = device }):train()
        local reference_norm = sm.nn.BatchNorm(8, { device = device }):train()
        local norm_output = sm.autocast(activations, function() return norm(bn_input) end)
        local reference_output = reference_norm(sm.autocast("float32", function() return bn_input:detach() end))
        assert(norm_output:dtype() == "bfloat16")
        check.tensor(norm_output:cast("float32"), reference_output:cast("bfloat16"):cast("float32"):shape(),
            reference_output:cast("bfloat16"):to_table({ flat = true }), 0)
        local bn_gradient = sm.ones({ 4, 8 }, sample_options)
        norm_output:backward(bn_gradient)
        assert(bn_input.grad and bn_input.grad:dtype() == "float32" and bn_input.grad:isfinite():all():get())
        sm.no_grad(function()
            local eval_norm = sm.nn.BatchNorm(8, { device = device }):eval()
            local eval_input = sm.full({ 4, 8 }, 0.4, sample_options)
            local eval_output = sm.autocast(activations, function() return eval_norm(eval_input) end)
            assert(eval_output:dtype() == "bfloat16")
            local functional = sm.autocast(activations, function()
                return sm.nn.batch_norm(eval_input, {
                    weight = eval_norm.weight, bias = eval_norm.bias,
                    running_mean = eval_norm.running_mean, running_var = eval_norm.running_var,
                    training = false,
                })
            end)
            assert(functional:dtype() == "bfloat16")
            check.tensor(functional:cast("float32"), eval_output:cast("float32"):shape(),
                eval_output:to_table({ flat = true }), 0)
        end)
    end

    local checkpointed = sm.remat(function(x, w)
        return sm.nn.silu(x:matmul(w))
    end)
    local w = sm.full({ 8, 8 }, 0.175, sample_options):requires_grad_()
    local replayed = sm.autocast(activations, checkpointed, input, w)
    assert(replayed:dtype() == "bfloat16")
    replayed:backward(gradient)
    assert(w.grad:dtype() == "float32")

    do
        local sequence = sm.full({ 2, 3, 4 }, 0.25, sample_options):requires_grad_()
        local rnn = sm.nn.RNN(4, 5, { device = device, seed = 31 })
        local expected_rnn = rnn(sequence:detach())
        local rnn_output = sm.autocast(activations, function() return rnn(sequence) end)
        assert(rnn_output:dtype() == "bfloat16" and rnn_output:shape()[1] == 2
            and rnn_output:shape()[2] == 3 and rnn_output:shape()[3] == 5)
        check.tensor(rnn_output, { 2, 3, 5 }, expected_rnn:cast("bfloat16"):to_table({ flat = true }), 0.01)
        rnn_output:cast("float32"):sum():backward()
        assert(sequence.grad and sequence.grad:dtype() == "float32" and sequence.grad:isfinite():all():get())
        assert(rnn.weight_ih.grad and rnn.weight_ih.grad:dtype() == "float32")

        local lstm_input = sm.full({ 2, 3, 4 }, 0.3, sample_options):requires_grad_()
        local lstm = sm.nn.LSTM(4, 5, { device = device, seed = 32 })
        local expected_output, expected_hidden, expected_cell = lstm(lstm_input:detach())
        local output, hidden_state, cell_state = sm.autocast(activations, function()
            return lstm(lstm_input)
        end)
        assert(output:dtype() == "bfloat16" and hidden_state:dtype() == "bfloat16"
            and cell_state:dtype() == "bfloat16")
        check.tensor(output, { 2, 3, 5 }, expected_output:cast("bfloat16"):to_table({ flat = true }), 0.01)
        check.tensor(hidden_state, { 2, 5 }, expected_hidden:cast("bfloat16"):to_table({ flat = true }), 0.01)
        check.tensor(cell_state, { 2, 5 }, expected_cell:cast("bfloat16"):to_table({ flat = true }), 0.01)
        output:cast("float32"):sum():backward()
        assert(lstm_input.grad and lstm_input.grad:dtype() == "float32"
            and lstm.weight_hh.grad and lstm.weight_hh.grad:dtype() == "float32")

        local cell_input = sm.full({ 2, 4 }, 0.4, sample_options):requires_grad_()
        local cell_layer = sm.nn.LSTMCell(4, 5, { device = device, seed = 33 })
        local cell_hidden, cell_value = sm.autocast(activations, function() return cell_layer(cell_input) end)
        assert(cell_hidden:dtype() == "bfloat16" and cell_value:dtype() == "bfloat16")
        cell_hidden:cast("float32"):sum():backward()
        assert(cell_input.grad and cell_input.grad:dtype() == "float32")
        assert(cell_layer.bias_ih.grad and cell_layer.bias_ih.grad:dtype() == "float32")

        local bilinear_left = sm.full({ 2, 3 }, 0.2, sample_options):requires_grad_()
        local bilinear_right = sm.full({ 2, 4 }, -0.15, sample_options):requires_grad_()
        local bilinear_layer = sm.nn.Bilinear(3, 4, 5, { device = device, seed = 34 })
        local bilinear_expected = bilinear_layer(bilinear_left:detach(), bilinear_right:detach())
        local bilinear_output = sm.autocast(activations, function()
            return bilinear_layer(bilinear_left, bilinear_right)
        end)
        assert(bilinear_output:dtype() == "bfloat16")
        check.tensor(bilinear_output, { 2, 5 }, bilinear_expected:cast("bfloat16"):to_table({ flat = true }), 0)
        bilinear_output:cast("float32"):sum():backward()
        assert(bilinear_left.grad and bilinear_left.grad:dtype() == "float32"
            and bilinear_right.grad and bilinear_right.grad:dtype() == "float32"
            and bilinear_layer.weight.grad and bilinear_layer.weight.grad:dtype() == "float32")
        local functional_bilinear = sm.autocast(activations, function()
            return sm.nn.bilinear(bilinear_left:detach(), bilinear_right:detach(),
                bilinear_layer.weight:detach(), bilinear_layer.bias:detach())
        end)
        assert(functional_bilinear:dtype() == "bfloat16")
    end
end

test_activation_policy()
if device == "cpu" then
    local x = sm.tensor({ -0.75, 0.51 })
    assert(sm.autocast("float32", sm.nn.gelu, x, "none"):dtype() == "float32")
    sm.autocast({ activations = "bfloat16", matmul = "float32" }, function()
        assert(precision.get("activations") == "bfloat16" and precision.get("matmul") == "float32")
    end)
    assert(precision.get("activations") == "float32" and precision.get("matmul") == "float32")
    sm.autocast({ matmul = "float16" }, function()
        assert(precision.get("matmul") == "float16" and precision.get("activations") == "float32")
    end)
    assert(precision.get("matmul") == "float32")
    check.fails("boom", function()
        sm.autocast({ activations = "bfloat16", matmul = "float32" }, function() error("boom") end)
    end)
    assert(precision.get("activations") == "float32" and precision.get("matmul") == "float32")
    check.fails("unknown autocast option: autocast", function()
        sm.autocast({ autocast = "bfloat16" }, function() end)
    end)
    print("PASS CPU precision defaults, scope arguments, dtype validation, and combined autocast options")
    return
end

if not cuda_matmul.supports_fast_bfloat16() then
    check.fails("compute capability 8.0", function() sm.matmul_precision("bfloat16", function() end) end)
    check.fails("compute capability 8.0", function() sm.autocast("bfloat16", function() end) end)
    print("PASS CUDA precision requests reject unsupported hardware")
    return
end

local function sample(shape, phase)
    local count = 1
    for _, size in ipairs(shape) do count = count * size end
    local values = {}
    for i = 1, count do values[i] = math.sin(i + phase) * 0.731 end
    return sm.tensor(values, shape, { device = "cuda" })
end

local function close(a, b, tolerance)
    a, b = a:cast("float32"), b:cast("float32")
    assert((a - b):abs():max():get() <= tolerance)
end

local a, b = sample({ 8, 8 }, 0), sample({ 8, 8 }, 1)
local full = a:matmul(b)
local api = require("snowmoon.backend.cuda.runtime").load()
local library, requests = api.cublas, 0
api.cublas = setmetatable({ cublasGemmEx = function(...)
    if select(18, ...) == 75 then requests = requests + 1 end
    return library.cublasGemmEx(...)
end }, { __index = library })
local ok, problem = pcall(sm.matmul_precision, "bfloat16", function()
    local fast = a:matmul(b)
    assert(fast:dtype() == "float32" and requests == 1)
    close(fast, full, 0.02)
    check.fails("scope failure", function()
        sm.matmul_precision("float32", function()
            close(a:matmul(b), full, 0)
            error("scope failure")
        end)
    end)
    close(a:matmul(b), fast, 0)
    local child = coroutine.create(function() close(a:matmul(b), full, 0) end)
    assert(coroutine.resume(child))
    assert(requests == 2)
end)
api.cublas = library
assert(ok, problem)
close(a:matmul(b), full, 0)

local x = sample({ 8, 8 }, 2):requires_grad_()
local weight = sample({ 8, 8 }, 3):transpose(1, 2):requires_grad_()
local expected = sm.nn.gelu(x, "none"):cast("bfloat16")
local loss = sm.autocast("bfloat16", function()
    local activation = sm.nn.gelu(x, "none")
    assert(activation:dtype() == "bfloat16")
    close(activation, expected, 0)
    assert((activation + 1):dtype() == "float32")
    assert(sm.autocast("float32", sm.nn.gelu, x, "none"):dtype() == "float32")
    local product = activation:transpose(1, 2):matmul(weight)
    close(product, activation:cast("float32"):transpose(1, 2):matmul(weight), 1e-6)
    local fast = sm.matmul_precision("bfloat16", function() return activation:matmul(weight) end)
    close(fast, activation:matmul(weight:cast("bfloat16")), 1e-6)
    check.fails("eager-only", function() sm.jit(function(y) return y + 1 end)(a) end)
    return product:sum()
end)
loss:backward()
local dx, dw = x.grad, weight.grad
x:zero_grad()
weight:zero_grad()
sm.nn.gelu(x, "none"):cast("bfloat16"):cast("float32"):transpose(1, 2):matmul(weight):sum():backward()
assert(dx:dtype() == "float32" and dw:dtype() == "float32")
close(dx, x.grad, 1e-6)
close(dw, weight.grad, 1e-6)

local causal_softmax = require("snowmoon.ops.composites.causal_softmax")
local scores = sample({ 1, 1, 130, 130 }, 4):requires_grad_()
local probs = causal_softmax(scores, 3, nil, 0.2, 739)
local reduced = sm.autocast("bfloat16", causal_softmax, scores, 3, nil, 0.2, 739)
assert(reduced:dtype() == "bfloat16")
close(reduced, probs:cast("bfloat16"), 0)
local seed = sample(probs:shape(), 5)
probs:backward(seed)
local grad = scores.grad
scores:zero_grad()
sm.autocast("bfloat16", reduced.backward, reduced, seed)
close(grad, scores.grad, 0)

local low = x:cast("bfloat16")
local wide, explicit = sm.autocast("bfloat16", function()
    return low:mean(), low:mean(nil, nil, "bfloat16")
end)
assert(low:mean():dtype() == "bfloat16" and wide:dtype() == "float32" and explicit:dtype() == "bfloat16")
close(wide, low:cast("float32"):mean(), 0)

-- Autocast uses a temporary BF16 weight for forward and preserves the
-- rounded operand convention even when backward runs outside that scope.
local lhs = sample({ 8, 8 }, 6):cast("bfloat16"):requires_grad_()
local rhs = sample({ 8, 8 }, 7):transpose(1, 2):requires_grad_()
local seed_mat = sample({ 8, 8 }, 8)
local function mixed()
    return sm.matmul_precision("bfloat16", sm.autocast, "bfloat16", function() return lhs:matmul(rhs) end)
end
local expected_product = lhs:matmul(rhs:cast("bfloat16"))
local product = mixed()
close(product, expected_product, 0)
product:backward(seed_mat)
local dl, dr = lhs.grad, rhs.grad
lhs:zero_grad()
rhs:zero_grad()
expected_product:backward(seed_mat)
close(dl, lhs.grad, 0)
close(dr, rhs.grad, 0)
lhs:zero_grad()
rhs:zero_grad()
local rounded_seed = seed_mat:cast("bfloat16")
local rounded_weight = rhs:cast("bfloat16")
sm.matmul_precision("bfloat16", function() mixed():backward(seed_mat) end)
close(lhs.grad, rounded_seed:matmul(rounded_weight:transpose(1, 2)), 0)
close(rhs.grad, lhs:transpose(1, 2):matmul(rounded_seed), 0)
local stale_product = mixed()
sm.no_grad(function() rhs:set_(3, 1, 1) end)
check.fails("matmul saved input 2 was modified in place", function() stale_product:backward(seed_mat) end)

local signal = sample({ 8, 8 }, 9):requires_grad_()
local plain_silu = sm.nn.silu(signal)
local narrow_silu = sm.autocast("bfloat16", sm.nn.silu, signal)
assert(narrow_silu:dtype() == "bfloat16")
close(narrow_silu, plain_silu:cast("bfloat16"), 0)
narrow_silu:backward(seed_mat)
local silu_grad = signal.grad
signal:zero_grad()
plain_silu:backward(seed_mat)
close(silu_grad, signal.grad, 0)
local sliced = signal:slice(1, 2, 7)
close(sm.autocast("bfloat16", sm.nn.silu, sliced), sm.nn.silu(sliced):cast("bfloat16"), 0)
local strided = signal:transpose(1, 2)
assert(sm.autocast("bfloat16", sm.nn.silu, strided):dtype() == "float32")
-- Activation-storage policy extends to elementwise activations, convolution families,
-- and normalization modules on CUDA while backward stays FP32.
do
    local function check_bf16_output(label, fn, shape)
        local values = {}
        for index = 1, shape[1] * shape[2] * (shape[3] or 1) * (shape[4] or 1) * (shape[5] or 1) do
            values[index] = math.sin(index * 1.37) * 0.7
        end
        local input = sm.tensor(values, shape, { device = "cuda" }):requires_grad_()
        local reference = fn(input):cast("bfloat16")
        local output = sm.autocast(activations, function() return fn(input) end)
        assert(output:dtype() == "bfloat16", label .. " did not use BF16 activation storage")
        assert((output:cast("float32") - reference:cast("float32")):abs():max():get() == 0,
            label .. " BF16 storage differs from explicit cast")
        output:cast("float32"):sum():backward()
        assert(input.grad and input.grad:dtype() == "float32" and input.grad:isfinite():all():get(),
            label .. " backward did not preserve FP32 gradients")
    end
    check_bf16_output("relu", function(x) return sm.relu(x) end, { 2, 3 })
    check_bf16_output("sigmoid", function(x) return sm.sigmoid(x) end, { 2, 3 })
    check_bf16_output("softmax", function(x) return sm.nn.softmax(x, 2) end, { 2, 3 })
    check_bf16_output("log_softmax", function(x) return sm.nn.log_softmax(x, 2) end, { 2, 3 })
    local conv1 = sm.nn.Conv1d(1, 1, 2, { device = "cuda", seed = 201 })
    local conv2 = sm.nn.Conv2d(1, 1, 2, { device = "cuda", seed = 202 })
    local conv3 = sm.nn.Conv3d(1, 1, 2, { device = "cuda", seed = 203 })
    check_bf16_output("conv1d", conv1, { 1, 3, 1 })
    check_bf16_output("conv2d", conv2, { 1, 2, 2, 1 })
    check_bf16_output("conv3d", conv3, { 1, 2, 2, 2, 1 })
    local transpose1 = sm.nn.ConvTranspose1d(1, 1, 2, { device = "cuda", seed = 204 })
    local transpose2 = sm.nn.ConvTranspose2d(1, 1, 2, { device = "cuda", seed = 205 })
    check_bf16_output("conv_transpose1d", transpose1, { 1, 3, 1 })
    check_bf16_output("conv_transpose2d", transpose2, { 1, 2, 2, 1 })
    local layer_norm = sm.nn.LayerNorm(4, { device = "cuda" })
    local rms_norm = sm.nn.RMSNorm(4, { device = "cuda" })
    local group_norm = sm.nn.GroupNorm(4, { groups = 2, device = "cuda" })
    local instance_norm = sm.nn.InstanceNorm(4, { device = "cuda" })
    check_bf16_output("layer_norm", layer_norm, { 2, 2, 4 })
    check_bf16_output("rms_norm", rms_norm, { 2, 2, 4 })
    check_bf16_output("group_norm", group_norm, { 2, 2, 4 })
    check_bf16_output("instance_norm", instance_norm, { 2, 2, 4 })
    check_bf16_output("max_pool1d", sm.nn.MaxPool1d(2), { 1, 4, 1 })
    check_bf16_output("avg_pool1d", sm.nn.AvgPool1d(2), { 1, 4, 1 })
    check_bf16_output("max_pool2d", sm.nn.MaxPool2d(2), { 1, 4, 4, 1 })
    check_bf16_output("avg_pool2d", sm.nn.AvgPool2d(2), { 1, 4, 4, 1 })
    check_bf16_output("max_pool3d", sm.nn.MaxPool3d(2), { 1, 2, 2, 2, 1 })
    check_bf16_output("avg_pool3d", sm.nn.AvgPool3d(2), { 1, 2, 2, 2, 1 })
    check_bf16_output("adaptive_max_pool2d", sm.nn.AdaptiveMaxPool2d(1), { 1, 4, 4, 1 })
    check_bf16_output("adaptive_avg_pool3d", sm.nn.AdaptiveAvgPool3d(1), { 1, 2, 2, 2, 1 })
    check_bf16_output("lp_pool2d", function(x) return sm.nn.lp_pool2d(x, 2, 2) end, { 1, 4, 4, 1 })
    check_bf16_output("resize2d", function(x) return sm.nn.resize2d(x, { 3, 3 }) end, { 1, 2, 2, 1 })
    check_bf16_output("normalize", function(x)
        return sm.nn.functional.normalize(x, { axis = 2 })
    end, { 2, 3 })
    check_bf16_output("normalize_module", sm.nn.Normalize({ axis = 2 }), { 2, 3 })
    check_bf16_output("pixel_shuffle", function(x) return sm.nn.pixel_shuffle(x, 2) end, { 1, 2, 2, 4 })
    check_bf16_output("pixel_unshuffle", function(x) return sm.nn.pixel_unshuffle(x, 2) end, { 1, 2, 2, 4 })
    check_bf16_output("channel_shuffle", function(x) return sm.nn.channel_shuffle(x, 2) end, { 2, 6 })
    check_bf16_output("gelu", function(x) return sm.nn.gelu(x) end, { 2, 3 })
    check_bf16_output("gelu_exact", function(x) return sm.nn.gelu(x, "none") end, { 2, 3 })
    check_bf16_output("softplus", function(x) return sm.nn.softplus(x) end, { 2, 3 })
    check_bf16_output("hardswish", function(x) return sm.nn.hardswish(x) end, { 2, 3 })
    check_bf16_output("mish", function(x) return sm.nn.mish(x) end, { 2, 3 })
    check_bf16_output("softsign", function(x) return sm.nn.softsign(x) end, { 2, 3 })
    check_bf16_output("hardsigmoid", function(x) return sm.nn.hardsigmoid(x) end, { 2, 3 })
    check_bf16_output("tanhshrink", function(x) return sm.nn.tanhshrink(x) end, { 2, 3 })
    check_bf16_output("hardtanh", function(x) return sm.nn.hardtanh(x) end, { 2, 3 })
    check_bf16_output("celu", function(x) return sm.nn.celu(x) end, { 2, 3 })
    check_bf16_output("relu6", function(x) return sm.nn.relu6(x) end, { 2, 3 })
    check_bf16_output("softshrink", function(x) return sm.nn.softshrink(x) end, { 2, 3 })
    check_bf16_output("hardshrink", function(x) return sm.nn.hardshrink(x) end, { 2, 3 })
    check_bf16_output("threshold", function(x) return sm.nn.threshold(x, 0.5, 0.1) end, { 2, 3 })
    check_bf16_output("glu", function(x) return sm.nn.glu(x, 2) end, { 2, 4 })
    check_bf16_output("softmin", function(x) return sm.nn.softmin(x, 2) end, { 2, 3 })
    local prelu_weight = sm.tensor({ 0.25 }, { 1 }, { device = "cuda" })
    check_bf16_output("prelu", function(x) return sm.nn.prelu(x, prelu_weight) end, { 2, 3 })
    check_bf16_output("local_response_norm", function(x) return sm.nn.local_response_norm(x, { size = 2 }) end,
        { 1, 1, 2, 2 })
    do
        local query = sample({ 1, 1, 4, 4 }, 17):requires_grad_()
        local key = sample({ 1, 1, 4, 4 }, 18)
        local value = sample({ 1, 1, 4, 4 }, 19)
        local expected = sm.nn.scaled_dot_product_attention(query:detach(), key, value):cast("bfloat16")
        local output = sm.autocast(activations, function()
            return sm.nn.scaled_dot_product_attention(query, key, value)
        end)
        assert(output:dtype() == "bfloat16", "scaled_dot_product_attention did not use activation storage")
        assert((output:cast("float32") - expected:cast("float32")):abs():max():get() <= 0.05,
            "scaled_dot_product_attention activation storage differs too far from eager")
        output:cast("float32"):sum():backward()
        assert(query.grad and query.grad:dtype() == "float32" and query.grad:isfinite():all():get())
    end
    do
        local gate = sm.tensor({ 0.2, -0.4, 0.7, 1.1, -1.3, 0.5 }, { 2, 3 }, { device = "cuda" }):requires_grad_()
        local up = sm.tensor({ 0.3, -0.5, 0.8, 0.2, -0.1, 0.6 }, { 2, 3 }, { device = "cuda" }):requires_grad_()
        local expected = sm.nn.swiglu(gate:detach(), up:detach()):cast("bfloat16")
        local output = sm.autocast(activations, function() return sm.nn.swiglu(gate, up) end)
        assert(output:dtype() == "bfloat16")
        assert((output:cast("float32") - expected:cast("float32")):abs():max():get() == 0)
        output:cast("float32"):sum():backward()
        assert(gate.grad:dtype() == "float32" and up.grad:dtype() == "float32")
        assert(gate.grad:isfinite():all():get() and up.grad:isfinite():all():get())
    end
    sm.autocast({ activations = "bfloat16", matmul = "bfloat16" }, function()
        assert(precision.get("activations") == "bfloat16" and precision.get("matmul") == "bfloat16")
    end)
    assert(precision.get("activations") == "float32" and precision.get("matmul") == "float32")
end

-- FP16 activation storage uses the same cast-out/FP32-internals contract.
do
    local half = { activations = "float16" }
    local function half_sample(shape, phase)
        local count = 1
        for _, size in ipairs(shape) do count = count * size end
        local values = {}
        for index = 1, count do values[index] = math.sin(index * 1.19 + phase) * 0.6 end
        return sm.tensor(values, shape, { device = "cuda" })
    end
    local function check_half(label, fn, shape, tolerance)
        local input = half_sample(shape, 23):requires_grad_()
        local reference = fn(input):cast("float16")
        local output = sm.autocast(half, function() return fn(input) end)
        assert(output:dtype() == "float16", label .. " did not use FP16 activation storage")
        assert((output:cast("float32") - reference:cast("float32")):abs():max():get() <= (tolerance or 0),
            label .. " FP16 storage differs from explicit cast")
        output:cast("float32"):sum():backward()
        assert(input.grad and input.grad:dtype() == "float32" and input.grad:isfinite():all():get(),
            label .. " backward did not preserve FP32 gradients")
    end
    check_half("linear", sm.nn.Linear(4, 4, { device = "cuda", seed = 251 }), { 2, 4 })
    check_half("layer_norm", sm.nn.LayerNorm(4, { device = "cuda" }), { 2, 2, 4 })
    check_half("rms_norm", sm.nn.RMSNorm(4, { device = "cuda" }), { 2, 2, 4 })
    check_half("group_norm", sm.nn.GroupNorm(4, { groups = 2, device = "cuda" }), { 2, 2, 4 })
    check_half("gelu", function(x) return sm.nn.gelu(x) end, { 2, 3 })
    check_half("silu", function(x) return sm.nn.silu(x) end, { 2, 3 })
    check_half("softmax", function(x) return sm.nn.softmax(x, 2) end, { 2, 3 })
    check_half("sigmoid", function(x) return x:sigmoid() end, { 2, 3 })
    check_half("normalize", function(x) return sm.nn.functional.normalize(x, { axis = 2 }) end, { 2, 3 })

    local embedding = sm.nn.Embedding(7, 4, { device = "cuda", seed = 252 })
    embedding.weight:requires_grad_()
    local ids = sm.indices({ 1, 3, 2, 3 }, { 2, 2 }, { device = "cuda", dtype = "int64" })
    local embedded = sm.autocast(half, function() return embedding(ids) end)
    assert(embedded:dtype() == "float16" and embedded:shape()[1] == 2 and embedded:shape()[3] == 4)
    embedded:cast("float32"):sum():backward()
    assert(embedding.weight.grad and embedding.weight.grad:dtype() == "float32")
    assert(embedding.weight.grad:isfinite():all():get())

    local bag = sm.nn.EmbeddingBag(7, 4, { device = "cuda", seed = 253 })
    bag.weight:requires_grad_()
    local bag_ids = sm.indices({ 1, 3, 2, 3 }, { 4 }, { device = "cuda", dtype = "int64" })
    local bag_offsets = sm.indices({ 0, 2, 4 }, { 3 }, { device = "cuda", dtype = "int64" })
    local bag_output = sm.autocast(half, function() return bag(bag_ids, bag_offsets) end)
    assert(bag_output:dtype() == "float16" and bag_output:shape()[1] == 2 and bag_output:shape()[2] == 4)
    bag_output:cast("float32"):sum():backward()
    assert(bag.weight.grad and bag.weight.grad:dtype() == "float32"
        and bag.weight.grad:isfinite():all():get())

    local query = half_sample({ 1, 1, 4, 4 }, 31):requires_grad_()
    local key = half_sample({ 1, 1, 4, 4 }, 32):requires_grad_()
    local value = half_sample({ 1, 1, 4, 4 }, 33):requires_grad_()
    local attended = sm.autocast(half, function()
        return sm.nn.scaled_dot_product_attention(query, key, value)
    end)
    assert(attended:dtype() == "float16")
    attended:cast("float32"):sum():backward()
    assert(query.grad:dtype() == "float32" and key.grad:dtype() == "float32"
        and value.grad:dtype() == "float32" and query.grad:isfinite():all():get())

    local bilinear = sm.nn.Bilinear(4, 4, 3, { device = "cuda", seed = 254 })
    local left = half_sample({ 2, 4 }, 41):requires_grad_()
    local right = half_sample({ 2, 4 }, 42):requires_grad_()
    local bilinear_output = sm.autocast(half, function() return bilinear(left, right) end)
    assert(bilinear_output:dtype() == "float16" and bilinear_output:shape()[2] == 3)
    bilinear_output:cast("float32"):sum():backward()
    assert(left.grad:dtype() == "float32" and right.grad:dtype() == "float32"
        and bilinear.weight.grad:dtype() == "float32" and bilinear.bias.grad:dtype() == "float32")

    local sequence = half_sample({ 2, 3, 4 }, 51):requires_grad_()
    local rnn = sm.nn.RNN(4, 5, { device = "cuda", seed = 255 })
    local rnn_output = sm.autocast(half, function() return rnn(sequence) end)
    assert(rnn_output:dtype() == "float16" and rnn_output:shape()[1] == 2)
    rnn_output:cast("float32"):sum():backward()
    assert(sequence.grad:dtype() == "float32" and sequence.grad:isfinite():all():get())
    assert(rnn.weight_ih.grad:dtype() == "float32" and rnn.weight_hh.grad:dtype() == "float32")
    assert(precision.get("activations") == "float32")
end

print("PASS CUDA precision scopes, activation storage, FP32 gradients, combined autocast, and backward inside and outside autocast")
