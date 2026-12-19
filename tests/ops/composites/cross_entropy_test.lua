local sm = require("snowmoon")
local check = require("tests.check")

local targets = sm.indices({ 2, 1, 1, 2 }, { 2, 2 }):select(2, 2)
local logits = sm.tensor({ 0, 0, 0, 0 }, { 2, 2 }):requires_grad_()
local loss = sm.nn.cross_entropy(logits, targets)
check.tensor(loss, {}, { math.log(2) }, 1e-6)
loss:backward()
check.tensor(logits.grad, { 2, 2 }, { -0.25, 0.25, 0.25, -0.25 }, 1e-6)

local large = sm.tensor({ 10000, 9999 }, { 1, 2 })
check.tensor(sm.nn.cross_entropy(large, sm.indices({ 1 })), {}, { math.log(1 + math.exp(-1)) }, 1e-6)
check.gradient(function(x) return sm.nn.cross_entropy(x, targets) end,
    { sm.tensor({ 1, 0.2, -0.5, 1.5 }, { 2, 2 }) })
check.fails("use sm.indices", function() sm.nn.cross_entropy(large, sm.tensor({ 1 })) end)
check.fails("class out of range", function() sm.nn.cross_entropy(large, sm.indices({ 0 })) end)
check.fails("one target per sample", function() sm.nn.cross_entropy(large, targets) end)

local compiled = sm.jit(sm.nn.cross_entropy)
local selected = sm.indices({ 2 })
check.tensor(compiled(large, selected), {}, { 1 + math.log(1 + math.exp(-1)) }, 1e-6)
check.fails("class out of range", function() compiled(large, sm.indices({ 3 })) end)
local pending = compiled(logits, targets)
targets:set_(2, 1)
check.fails("saved input 2 was modified in place", function() pending:backward() end)

local offset_logits = sm.tensor({
    99, 99, 99,
    10000, 10000, 9999,
    -10000, -10001, -10020,
    -math.huge, -0.125, -1e30,
}, { 4, 3 }):slice(1, 2, 4):requires_grad_()
local dense_labels = sm.indices({ 99LL, 2LL, 1LL, 2LL }, nil, { dtype = "int64" }):slice(1, 2, 4)
local fused_loss, reference_loss = sm.nn.cross_entropy(offset_logits, dense_labels), compiled(offset_logits, dense_labels)
check.tensor(fused_loss, {}, { reference_loss:get() }, 1e-6)
local function gradient(fn, scores, labels)
    return sm.grad(function(x) return fn(x, labels) end)(scores)
end
local fused_gradient = gradient(sm.nn.cross_entropy, offset_logits, dense_labels)
local reference_gradient = gradient(compiled, offset_logits, dense_labels)
for row = 1, 3 do
    for col = 1, 3 do
        assert(math.abs(fused_gradient:get(row, col) - reference_gradient:get(row, col)) <= 2e-7,
            "cross_entropy gradient disagrees with its composition")
    end
end
check.gradient(function(x) return sm.nn.cross_entropy(x, sm.indices({ 1, 2 })) end,
    { sm.tensor({ 1, 0.2, -0.5, 1.5 }, { 2, 2 }) })

for _, label in ipairs({ -1LL, 4294967297LL, 9223372036854775807LL }) do
    check.fails("class out of range", function()
        sm.nn.cross_entropy(large, sm.indices({ label }, nil, { dtype = "int64" }))
    end)
end
for _, values in ipairs({ { 0 / 0, 1 }, { math.huge, 1 }, { -math.huge, -math.huge } }) do
    local scores = sm.tensor(values, { 1, 2 })
    local actual, expected = sm.nn.cross_entropy(scores, selected):get(), compiled(scores, selected):get()
    assert(actual ~= actual and expected ~= expected, "cross_entropy changed non-finite logits behavior")
end

local saved_labels = sm.nn.cross_entropy(offset_logits, dense_labels)
dense_labels:set_(3, 1)
check.fails("saved input 2 was modified in place", function() saved_labels:backward() end)
local saved_scores = sm.nn.cross_entropy(offset_logits, dense_labels)
sm.no_grad(function() offset_logits:set_(0, 1, 1) end)
check.fails("saved input 1 was modified in place", function() saved_scores:backward() end)

if large:device() == "cuda" then
    local compiler = require("snowmoon.backend.cuda.compiler")
    for _, classes in ipairs({ 33, 65, 128, 129, 1025 }) do
        local values = {}
        for i = 1, 5 * classes do values[i] = (i % 13 - 6) / 3 end
        local scores = sm.tensor(values, { 5, classes })
        local labels = sm.indices({ 1, classes, 1, 2, classes })
        local enqueue, kernel = compiler.enqueue, nil
        compiler.enqueue = function(name, ...)
            if name == "sm_cross_entropy_rows" or name == "sm_cross_entropy_forward" then kernel = name end
            return enqueue(name, ...)
        end
        local ok, loss = pcall(sm.nn.cross_entropy, scores, labels)
        compiler.enqueue = enqueue
        assert(ok, loss)
        local expected
        if classes <= 128 then
            expected = "sm_cross_entropy_rows"
        elseif classes <= 1024 then
            expected = "sm_cross_entropy_forward"
        end
        assert(kernel == expected, "unexpected cross_entropy kernel for " .. classes .. " classes")
        check.tensor(loss, {}, { compiled(scores, labels):get() }, 1e-6)
        local actual_grad = gradient(sm.nn.cross_entropy, scores, labels)
        local expected_grad = gradient(compiled, scores, labels)
        assert((actual_grad - expected_grad):abs():max():get() <= 2e-7,
            "cross_entropy gradient disagreement at " .. classes .. " classes")
        labels:set_(classes + 1, 5)
        check.fails("class out of range", function() sm.nn.cross_entropy(scores, labels) end)
    end
end
