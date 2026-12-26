-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local nn = sm.nn
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }
local x = sm.tensor({ -2, -0.5, 0, 0.5, 2 }, nil, options)
local smooth = sm.tensor({ -2, -0.5, 0.5, 2 }, nil, options)
local leaky_slope = 0.1
local alpha = 1.6732632423543772
local scale = 1.0507009873554805

check.tensor(nn.relu(x):to("cpu"), { 5 }, { 0, 0, 0, 0.5, 2 })
check.tensor(x:relu():to("cpu"), { 5 }, { 0, 0, 0, 0.5, 2 })
check.tensor(nn.leaky_relu(x, leaky_slope):to("cpu"), { 5 },
    { -2 * leaky_slope, -0.5 * leaky_slope, 0, 0.5, 2 }, 1e-6)
check.tensor(x:leaky_relu():to("cpu"), { 5 }, { -0.02, -0.005, 0, 0.5, 2 }, 1e-7)
check.tensor(nn.elu(x):to("cpu"), { 5 },
    { math.exp(-2) - 1, math.exp(-0.5) - 1, 0, 0.5, 2 }, 1e-6)
check.tensor(nn.selu(x):to("cpu"), { 5 }, {
    scale * alpha * (math.exp(-2) - 1), scale * alpha * (math.exp(-0.5) - 1),
    0, scale * 0.5, scale * 2,
}, 1e-5)
check.tensor(nn.sigmoid(x):to("cpu"), { 5 }, {
    1 / (1 + math.exp(2)), 1 / (1 + math.exp(0.5)), 0.5,
    1 / (1 + math.exp(-0.5)), 1 / (1 + math.exp(-2)),
}, 1e-6)
check.tensor(nn.tanh(x):to("cpu"), { 5 }, {
    math.tanh(-2), math.tanh(-0.5), 0, math.tanh(0.5), math.tanh(2),
}, 1e-6)

local modules = {
    { "ReLU", nn.ReLU(), nn.relu(x) },
    { "LeakyReLU", nn.LeakyReLU(leaky_slope), nn.leaky_relu(x, leaky_slope) },
    { "ELU", nn.ELU(0.5), nn.elu(x, 0.5) },
    { "SELU", nn.SELU(), nn.selu(x) },
    { "Sigmoid", nn.Sigmoid(), nn.sigmoid(x) },
    { "Tanh", nn.Tanh(), nn.tanh(x) },
}
for _, entry in ipairs(modules) do
    local output = entry[2](x:detach())
    assert(output:shape()[1] == 5, entry[1])
    assert((output - entry[3]:detach()):abs():max():get() < 1e-6, entry[1])
end
assert((nn.GELU()(x) - nn.gelu(x)):abs():max():get() == 0)
assert((nn.GELU("none")(x) - nn.gelu(x, "none")):abs():max():get() == 0)
assert((nn.SiLU()(x) - nn.silu(x)):abs():max():get() == 0)
local logits = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }, options)
assert((nn.Softmax()(logits) - nn.softmax(logits)):abs():max():get() < 1e-6)
assert((nn.Softmax(1)(logits) - nn.softmax(logits, 1)):abs():max():get() < 1e-6)
assert((nn.LogSoftmax()(logits) - nn.log_softmax(logits)):abs():max():get() < 1e-6)
assert((nn.Identity()(x) - x):abs():max():get() == 0)
assert(sm.tensor({ 1, 2 }):relu():get(1) == 1)

for _, fn in ipairs({
    function(t) return nn.relu(t):sum() end,
    function(t) return nn.leaky_relu(t, 0.2):sum() end,
    function(t) return nn.elu(t):sum() end,
    function(t) return nn.selu(t):sum() end,
}) do
    check.gradient(fn, { smooth:clone() })
end
for _, factory in ipairs({
    function() return nn.ReLU() end,
    function() return nn.LeakyReLU(0.2) end,
    function() return nn.ELU(0.5) end,
    function() return nn.SELU() end,
    function() return nn.GELU() end,
    function() return nn.SiLU() end,
    function() return nn.Sigmoid() end,
    function() return nn.Tanh() end,
}) do
    local layer = factory()
    check.gradient(function(t) return layer(t):sum() end, { smooth:clone() })
end

do
    local bf = sm.tensor({ -2, -0.5, 0, 0.5, 2 }, nil, options):cast("bfloat16")
    for _, call in ipairs({
        function(value) return nn.relu(value) end,
        function(value) return nn.leaky_relu(value, 0.1) end,
        function(value) return nn.elu(value, 0.5) end,
        function(value) return nn.selu(value) end,
        function(value) return nn.sigmoid(value) end,
        function(value) return nn.tanh(value) end,
    }) do
        local input = bf:detach():requires_grad_()
        local output = call(input)
        assert(output:dtype() == "bfloat16")
        local reference = call(bf:cast("float32")):cast("bfloat16")
        assert((output:cast("float32") - reference:cast("float32")):abs():max():get() == 0)
        output:cast("float32"):sum():backward()
        assert(input.grad and input.grad:dtype() == "float32" and input.grad:isfinite():all():get())
    end
end
if device == "cpu" then
    local values = {}
    for index = 1, 2 * 17 do values[index] = ((index * 37) % 101 - 50) / 13 end
    local raw = sm.tensor(values, { 2, 17 })
    for index, call in ipairs({
        function(v) return nn.relu(v) end,
        function(v) return nn.leaky_relu(v, 0.1) end,
        function(v) return nn.elu(v, 0.5) end,
        function(v) return nn.selu(v) end,
        function(v) return nn.sigmoid(v) end,
        function(v) return nn.tanh(v) end,
    }) do
        local bf = raw:cast("bfloat16"):requires_grad_()
        local wide = raw:cast("bfloat16"):cast("float32"):requires_grad_()
        local output = call(bf)
        local reference = call(wide):cast("bfloat16")
        assert((output:cast("float32") - reference:cast("float32")):abs():max():get() == 0,
            "CPU native BF16 activation output differs at " .. index)
        output:cast("float32"):sum():backward()
        reference:cast("float32"):sum():backward()
        assert((bf.grad - wide.grad):abs():max():get() <= 1e-7,
            "CPU native BF16 activation gradient differs at " .. index)
    end
end
if device == "cuda" then
    sm.autocast({ activations = "bfloat16" }, function()
        local source = sm.tensor({ -2, -0.5, 0, 0.5, 2, -1.25 }, { 2, 3 }, { device = "cuda" })
        local wide = source:cast("bfloat16"):cast("float32")
        for index, entry in ipairs({
            { function(v) return nn.relu(v) end, 1 },
            { function(v) return nn.leaky_relu(v, 0.1) end, 2 },
            { function(v) return nn.elu(v, 0.5) end, 3 },
            { function(v) return nn.selu(v) end, 4 },
            { function(v) return nn.sigmoid(v) end, 5 },
            { function(v) return nn.tanh(v) end, 6 },
        }) do
            local call = entry[1]
            local input = source:cast("bfloat16"):requires_grad_()
            local output = call(input)
            assert(output:dtype() == "bfloat16", "native BF16 activation returned wrong dtype")
            local reference = sm.autocast("float32", call, wide):cast("bfloat16")
            assert((output:cast("float32") - reference:cast("float32")):abs():max():get() <= 0.02,
                "native BF16 activation differs from composition at " .. index)
            output:cast("float32"):sum():backward()
            assert(input.grad and input.grad:dtype() == "float32" and input.grad:isfinite():all():get())
            local reference_input = wide:detach():requires_grad_()
            sm.autocast("float32", call, reference_input):sum():backward()
            assert((input.grad - reference_input.grad):abs():max():get() <= 1e-4,
                "native BF16 activation gradient differs at " .. index)
        end
    end)
end
do
    local functions = {
        { "softplus", function(v) return nn.softplus(v) end, function(v) return math.log(1 + math.exp(v)) end },
        { "log_sigmoid", function(v) return nn.log_sigmoid(v) end, function(v) return -math.log(1 + math.exp(-v)) end },
        { "hardtanh", function(v) return nn.hardtanh(v, -1, 1) end, function(v) return math.max(-1, math.min(1, v)) end },
        { "hardswish", function(v) return nn.hardswish(v) end,
            function(v) return v * math.max(0, math.min(6, v + 3)) / 6 end },
        { "mish", function(v) return nn.mish(v) end,
            function(v) return v * math.tanh(math.log(1 + math.exp(v))) end },
    }
    local values = sm.tensor({ -2, -0.5, 0, 0.5, 2 }, nil, options)
    for _, entry in ipairs(functions) do
        local actual = entry[2](values):to("cpu")
        for index = 1, 5 do
            assert(math.abs(actual:get(index) - entry[3](values:to("cpu"):get(index))) <= 1e-6,
                entry[1] .. " value mismatch")
        end
        check.gradient(function(v) return entry[2](v):sum() end, { values:clone() })
        local bf_input = values:cast("bfloat16"):requires_grad_()
        local output = entry[2](bf_input)
        assert(output:dtype() == "bfloat16" and output:isfinite():all():get())
        output:cast("float32"):sum():backward()
        assert(bf_input.grad:dtype() == "float32")
    end
    for _, factory in ipairs({
        function() return nn.Softplus() end, function() return nn.LogSigmoid() end,
        function() return nn.Hardtanh(-1, 1) end, function() return nn.Hardswish() end,
        function() return nn.Mish() end,
    }) do
        local layer = factory()
        assert(layer(values):isfinite():all():get())
    end
    check.fails("min_val cannot exceed max_val", function() nn.Hardtanh(2, 1) end)
    check.fails("PReLU channels", function() nn.PReLU({ channels = 0 }) end)
    local prelu = nn.PReLU({ channels = 2, init = 0.25 })
    local p_input = sm.tensor({ 1, -2, 3, -4 }, { 2, 2 }, options)
    check.tensor(prelu(p_input):to("cpu"), { 2, 2 }, { 1, -0.5, 3, -1 })
    check.tensor(nn.prelu(sm.tensor({ 2, -4 }, { 2 }, options), sm.tensor({ 0.5 }, { 1 }, options)):to("cpu"),
        { 2 }, { 2, -2 })
    prelu.weight:zero_grad()
    local tracked_input = p_input:clone():requires_grad_()
    prelu(tracked_input):sum():backward()
    assert(tracked_input.grad and tracked_input.grad:isfinite():all():get())
    assert(prelu.weight.grad and prelu.weight.grad:dtype() == "float32")
    local bf_prelu = nn.PReLU({ channels = 2, device = device, dtype = "bfloat16" })
    assert(bf_prelu(sm.tensor({ 1, -2, 3, -4 }, { 2, 2 }, options):cast("bfloat16")):dtype() == "bfloat16")
end
do
    local vals = sm.tensor({ -2, -0.5, 0, 0.5, 2 }, nil, options)
    check.tensor(nn.softsign(vals):to("cpu"), { 5 }, { -2 / 3, -1 / 3, 0, 1 / 3, 2 / 3 }, 1e-6)
    check.tensor(nn.tanhshrink(vals):to("cpu"), { 5 },
        { -2 - math.tanh(-2), -0.5 - math.tanh(-0.5), 0, 0.5 - math.tanh(0.5), 2 - math.tanh(2) }, 1e-6)
    check.tensor(nn.hardsigmoid(vals):to("cpu"), { 5 },
        { 0.5 - 2 / 6, 0.5 - 0.5 / 6, 0.5, 0.5 + 0.5 / 6, 0.5 + 2 / 6 }, 1e-6)
    local glu_input = sm.tensor({ 1, 2, 3, 4 }, { 1, 4 }, options)
    check.tensor(nn.glu(glu_input):to("cpu"), { 1, 2 },
        { 1 / (1 + math.exp(-3)), 2 / (1 + math.exp(-4)) }, 1e-6)
    check.tensor(nn.threshold(vals, 0.5, 7):to("cpu"), { 5 }, { 7, 7, 7, 7, 2 }, 0)
    check.tensor(nn.softshrink(vals, 0.5):to("cpu"), { 5 }, { -1.5, 0, 0, 0, 1.5 }, 1e-6)
    check.tensor(nn.celu(vals):to("cpu"), { 5 },
        { math.exp(-2) - 1, math.exp(-0.5) - 1, 0, 0.5, 2 }, 1e-6)
    local logits = sm.tensor({ 1, 2 }, { 1, 2 }, options)
    check.tensor(nn.softmin(logits):to("cpu"), { 1, 2 },
        { math.exp(-1) / (math.exp(-1) + math.exp(-2)), math.exp(-2) / (math.exp(-1) + math.exp(-2)) }, 1e-6)
    for _, factory in ipairs({
        function() return nn.Softsign() end, function() return nn.Tanhshrink() end,
        function() return nn.Hardsigmoid() end,
        function() return nn.Threshold(0.5, 7) end, function() return nn.Softshrink(0.5) end,
        function() return nn.CELU() end, function() return nn.Softmin() end,
    }) do
        local layer = factory()
        assert(layer(vals):isfinite():all():get())
    end
    assert(nn.GLU()(glu_input):isfinite():all():get())
    local bf_vals = vals:cast("bfloat16")
    for _, fn in ipairs({ nn.softsign, nn.tanhshrink, nn.hardsigmoid, nn.threshold, nn.softshrink, nn.celu }) do
        local out = fn(bf_vals, 0.5, 7)
        assert(out:dtype() == "bfloat16" and out:isfinite():all():get())
    end
    check.fails("dimension must be even", function() nn.glu(sm.tensor({ 1, 2, 3 }, { 3 }, options)) end)
    check.fails("lambd must be non-negative", function() nn.Softshrink(-1) end)
    check.fails("alpha must be positive", function() nn.CELU(0) end)
    check.tensor(nn.relu6(vals):to("cpu"), { 5 }, { 0, 0, 0, 0.5, 2 }, 0)
    check.tensor(nn.hardshrink(vals, 1):to("cpu"), { 5 }, { -2, 0, 0, 0, 2 }, 0)
    assert(nn.ReLU6()(vals):isfinite():all():get())
    assert(nn.Hardshrink(0.5)(vals):isfinite():all():get())
    local bf6 = nn.relu6(vals:cast("bfloat16"))
    assert(bf6:dtype() == "bfloat16" and bf6:isfinite():all():get())
    check.fails("lambd must be non-negative", function() nn.hardshrink(vals, -1) end)
    check.fails("lambd must be non-negative", function() nn.Hardshrink(-1) end)
end
local compiled = sm.jit(function(t) return nn.relu(t) + nn.leaky_relu(t, 0.1) end)
check.tensor(compiled(sm.tensor({ -2, 2 }, nil, options)):to("cpu"), { 2 }, { -0.2, 4 }, 1e-6)
check.fails("finite number", function() nn.LeakyReLU(math.huge) end)
check.fails("finite number", function() nn.ELU(0 / 0) end)
check.fails("approximate", function() nn.GELU("bad") end)
check.fails("Softmax axis", function() nn.Softmax(0) end)
print("PASS " .. device .. " activation functions and modules")
