local sm = require("snowmoon")
local check = require("tests.check")
local precision = require("snowmoon.core.precision")
local cuda_matmul = require("snowmoon.backend.cuda.matmul")

local device = assert(arg[1], "expected cpu or cuda")
assert(precision.get("matmul") == "float32" and precision.get("autocast") == "float32")
local first, second = sm.matmul_precision("float32", function(a, b) return a, b end, nil, 7)
assert(first == nil and second == 7)
check.fails("expected float32 or bfloat16", function() sm.autocast("float16", function() end) end)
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
print("PASS CUDA precision scopes, activation rounding, FP32 gradients, and backward inside and outside autocast")
