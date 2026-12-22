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

    local checkpointed = sm.remat(function(x, w)
        return sm.nn.silu(x:matmul(w))
    end)
    local w = sm.full({ 8, 8 }, 0.175, sample_options):requires_grad_()
    local replayed = sm.autocast(activations, checkpointed, input, w)
    assert(replayed:dtype() == "bfloat16")
    replayed:backward(gradient)
    assert(w.grad:dtype() == "float32")
end

test_activation_policy()
if device == "cpu" then
    local x = sm.tensor({ -0.75, 0.51 })
    assert(sm.autocast("float32", sm.nn.gelu, x, "none"):dtype() == "float32")
    print("PASS CPU precision defaults, scope arguments, and dtype validation")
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
print("PASS CUDA precision scopes, activation rounding, FP32 gradients, and backward inside and outside autocast")
