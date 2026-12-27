-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local check = require("tests.check")
local dtype = require("snowmoon.core.dtype")
local tensor = require("snowmoon.core.tensor")
local device = arg[1] or "cpu"
local options = { device = device }

local function bytes(value)
    local compact = value:to("cpu")
    local state = tensor.state(compact)
    if state.count == 0 then return "" end
    return ffi.string(state.buffer.data + state.offset, state.count * dtype.resolve(value:dtype()).bytes)
end

local function same(actual, expected)
    assert(actual:device() == expected:device() and actual:dtype() == expected:dtype())
    assert(table.concat(actual:shape(), ",") == table.concat(expected:shape(), ","))
    assert(bytes(actual) == bytes(expected), "compiled draw differs from eager")
end

local key = sm.random.key(18446744073709551557ULL)
local another = sm.random.key(19)
local closures = sm.jit(function()
    return sm.rand({ 37 }, key, options), sm.randn({}, sm.random.key(29), options)
end)
local captured, scalar = closures()
same(captured, sm.rand({ 37 }, key, options))
same(scalar, sm.randn({}, sm.random.key(29), options))

local probabilities = sm.tensor({ 0.1, 0.2, 0.7, 0.1, 0.5, 0.9 }, { 3, 2 }, options):transpose(1, 2)
local captures = 0
local function random_outputs(weights, source)
    local derived = sm.random.fold_in(sm.random.fold_in(source, 3), 18446744073709551600ULL)
    return sm.rand({ 11, 3 }, source, options), sm.randn({ 43 }, derived, options),
        sm.randint(-9223372036854775807LL, 9223372036854775807LL, { 17 }, source, options),
        sm.randint(-7, 11, { 2, 0 }, derived, { device = device, dtype = "int32" }),
        sm.bernoulli(weights, derived),
        sm.categorical(weights, source, { axis = 2, samples = 10, dtype = "int32" }),
        sm.categorical(weights, derived, { axis = 1 }),
        sm.nn.dropout(weights, 0.25, derived)
end
local compile_draws = sm.jit(function(...)
    captures = captures + 1
    return random_outputs(...)
end)
for _, source in ipairs({ key, another, key }) do
    local expected = { random_outputs(probabilities, source) }
    local actual = { compile_draws(probabilities, source) }
    for i, value in ipairs(expected) do same(actual[i], value) end
end
assert(captures == 1, "changing the key retraced the function")
assert(bytes((compile_draws(probabilities, key))) ~= bytes((compile_draws(probabilities, another))))

local dropout = sm.nn.Dropout(0.4, { seed = 17 }):train()
local compiled_dropout = sm.jit(dropout)
local input = probabilities:clone():requires_grad_()
local x = input:detach():requires_grad_()
local ordinary = dropout(x, key)
local computed = compiled_dropout(input, key)
same(ordinary, computed)
ordinary:sum():backward()
computed:sum():backward()
same(input.grad, x.grad)
assert(dropout.generator:state_dict().block_low == 0)
dropout:eval()
assert(compiled_dropout(input, key) == input)

local rng = sm.random.generator(2)
local before = rng:state_dict()
check.fails("requires an immutable random key", function()
    sm.jit(function() return sm.randn({ 8 }, rng, options) end)()
end)
check.fails("tensor arguments or immutable random keys", function() compile_draws(probabilities, rng) end)
assert(before.block_low == rng:state_dict().block_low)
local function add_noise(x0) return x0 + sm.rand(x0:shape(), key, options) end
local mapped = sm.vmap(add_noise)(probabilities)
for row = 1, probabilities:shape()[1] do
    same(mapped:select(1, row), add_noise(probabilities:select(1, row)))
end
check.fails("captured functions must return captured tensors", function()
    sm.jit(function(k) return sm.random.fold_in(k, 3) end)(key)
end)

print("PASS " .. device .. " keyed JIT sampling, dynamic keys, eager byte parity, and dropout gradients")
