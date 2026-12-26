-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local prng = require("snowmoon.core.prng")

local function equal(a, b)
    check.tensor(a:to("cpu"), b:shape(), b:to_table({ flat = true }))
end

local function test_module(device)
    local options = { device = device }
    local input = sm.ones({ 17, 15 }, options):transpose(1, 2):requires_grad_()
    local layer = sm.nn.Dropout(0.25, { seed = 9007199254740993ULL })
    local rng = layer.generator
    local first = layer(input)
    assert(first ~= input and rng:state_dict().block_low == 64)
    local saved = rng:state_dict()
    local second = layer(input)
    assert((first - second):abs():sum():get() > 0)
    first:sum():backward()
    equal(input.grad, first)
    assert(rng:state_dict().block_low == 128, "backward consumed random draws")
    equal(sm.nn.Dropout(0.25, { generator = sm.random.generator(0):load_state_dict(saved) })(input), second)

    local parent = sm.nn.Module(function(self, x) return self.drop(x) end):register_module("drop", layer)
    assert(next(layer:state_dict()) == nil and #layer:parameters() == 0)
    assert(parent:eval()(input) == input)
    assert(rng:state_dict().block_low == 128)
    assert(parent:call({ training = true }, input) ~= input)
    assert(parent(input) == input and rng:state_dict().block_low == 192)
    parent:train()
    assert(parent:call({ training = false }, input) == input)
    assert(sm.no_grad(parent.forward, parent, input) ~= input and rng:state_dict().block_low == 256)
    local evaluation = input:detach():requires_grad_()
    parent:eval()(evaluation):sum():backward()
    check.tensor(evaluation.grad:sum(), {}, { input:numel() })
    layer:train()
    local empty = sm.ones({ 1, 0 }, options)
    assert(layer(empty) == empty)
    assert(sm.nn.Dropout(0, { generator = rng })(input) == input)
    assert(rng:state_dict().block_low == 256)

    local key = sm.random.key(0)
    local short = sm.ones({ 5 }, options)
    local expected = {}
    for block = 0, 1 do
        for _, word in ipairs({ prng.block(block, 0, 0, 5, 0, 0) }) do
            expected[#expected + 1] = word >= 2^31 and 2 or 0
            if #expected == 5 then break end
        end
    end
    check.tensor(sm.nn.dropout(short, 0.5, key), { 5 }, expected)
    local default = sm.nn.Dropout(nil, { seed = 42 })
    equal(default(input, key), sm.nn.dropout(input, 0.5, key))
    assert(default.generator:state_dict().block_low == 0)
    equal(layer(input, key):to("cpu"), layer(sm.ones({ 15, 17 }), key))
    equal(layer(input, key), layer(input, key))
    local bf16 = input:cast("bfloat16"):detach():requires_grad_()
    local reduced = layer(bf16, key)
    assert(reduced:dtype() == "bfloat16")
    equal(reduced, layer(input, key):cast("bfloat16"))
    reduced:cast("float32"):sum():backward()
    equal(bf16.grad, layer(input, key))

    local compiled = sm.jit(function(x) return sm.nn.dropout(x, 0.5, key) end)
    equal(compiled(input), sm.nn.dropout(input, 0.5, key))
    equal(compiled(input), sm.nn.dropout(input, 0.5, key))
    local recompute = sm.remat(function(x) return sm.nn.dropout(x, 0.5, key) end)
    input:zero_grad()
    recompute(input):sum():backward()
    equal(input.grad, compiled(input))
    check.fails("immutable random key", function()
        sm.jit(function(x) return sm.nn.dropout(x, 0.5, rng) end)(input)
    end)
    check.fails("mutable random generator", function()
        sm.remat(function(x) return sm.nn.dropout(x, 0.5, rng) end)(input)
    end)
    check.fails("reading module training mode", function() sm.jit(function(x) return layer(x) end)(input) end)
    check.fails("expects a float32, float64, or bfloat16 tensor", function() layer(sm.indices({ 1 }, nil, options)) end)
    check.fails("expects a random generator or key", function() layer(input, 3) end)
    check.fails("either seed or generator", function() sm.nn.Dropout(0.25, { seed = 1, generator = rng }) end)
    check.fails("generator must be a random generator", function() sm.nn.Dropout(0.25, { generator = key }) end)
    check.fails("probability", function() sm.nn.Dropout(1) end)
    assert(rng:state_dict().block_low == 256)
    print("PASS " .. device .. " Dropout modes, generator restore, keyed replay, CPU parity, BF16, and gradients")
end

return function(device)
    local values = {}
    for i = 1, 512 do values[i] = 1 end
    local input = sm.tensor(values, { 16, 32 }, { device = device }):transpose(1, 2):requires_grad_()
    local result = sm.nn.dropout(input, 0.25, 41009)
    local cpu = sm.nn.dropout(sm.tensor(values, { 32, 16 }, { device = "cpu" }), 0.25, 41009)
    local actual = result:to("cpu")
    assert((actual - cpu):abs():max():get() == 0)
    local sum = actual:sum():get()
    assert(sum > 0.85 * #values and sum < 1.15 * #values, "dropout mask density is outside the expected range")
    result:sum():backward()
    assert((input.grad:to("cpu") - actual):abs():max():get() == 0)
    check.gradient(function(x) return sm.nn.dropout(x:erf(), 0.25, 1337) end,
        { sm.tensor({ -1, -0.25, 0.5, 2 }, { 2, 2 }, { device = device }) })
    check.fails("probability", function() sm.nn.dropout(input, 1, 41009) end)
    print("PASS " .. device .. " seeded dropout, strided views, backward mask replay, and erf gradients")
    test_module(device)
end
