-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local checkpoint = require("benchmarks.shakespeare_char.checkpoint")
local causal_softmax = require("snowmoon.ops.composites.causal_softmax")

local replay = {}

local function install_layer(layer, mode)
    local direct = layer._scaled_attention
    layer._scaled_attention = function(query, key, value, causal, divisor, probability, seed)
        if probability ~= nil and type(probability) ~= "number" then
            return direct(query, key, value, causal, divisor, probability, seed)
        end
        if mode == "attention" then
            return checkpoint(function(q, k, v, mask)
                return direct(q, k, v, mask, divisor, probability, seed)
            end, query, key, value, causal)
        end
        local weights = checkpoint(function(q, k, mask)
            return causal_softmax(q:matmul(k:transpose(3, 4)), divisor, mask, probability, seed)
        end, query, key, causal)
        return weights:matmul(value)
    end
end

function replay.install(mode)
    assert(mode == "probabilities" or mode == "attention", "unknown replay boundary")
    local name = "examples.tiny_gpt.shakespeare_char_model"
    local make_model = require(name)
    package.loaded[name] = function(...)
        local model = make_model(...)
        for _, block in ipairs(model.blocks) do install_layer(block.attention, mode) end
        return model
    end
end

function replay.verify(device)
    local sm = require("snowmoon")
    local check = require("tests.check")
    local tape = require("snowmoon.autograd.tape")
    local options = { device = device, requires_grad = true }
    local input = sm.tensor({ 2 }, {}, options)
    local constant = sm.tensor({ 3 }, {}, { device = device })
    local output = checkpoint(function(a, b, scale) return (a * b + a) * scale end, input, input, constant)
    assert(output:get() == 18)
    output:backward()
    output:backward()
    assert(input.grad:get() == 30)
    constant:set_(4)
    check.fails("checkpoint saved input 3 was modified in place", function() output:backward() end)
    assert(input.grad:get() == 30)

    local identity = checkpoint(function(value) return value end, input)
    assert(identity ~= input and tape.is_leaf(tape.graph(), input))
    identity:backward()
    assert(input.grad:get() == 31)

    local hidden = sm.tensor({ 1, 2, 3, 4, -1, 1, 0, 0.5, 2, 2, 1, -1 }, { 1, 3, 4 }, options)
    local attention = sm.nn.Attention(4, { heads = 2, context = 3, seed = 1729, device = device })
    local reference = attention(hidden, 0.2, 123)
    reference:sum():backward()
    local reference_grad = hidden.grad
    local direct = attention._scaled_attention
    for _, boundary in ipairs({ "probabilities", "attention" }) do
        attention._scaled_attention = direct
        install_layer(attention, boundary)
        hidden:zero_grad()
        local replayed = attention(hidden, 0.2, 123)
        assert((replayed - reference):abs():max():get() == 0)
        replayed:sum():backward()
        assert((hidden.grad - reference_grad):abs():max():get() == 0)
    end
    print(("PASS %s replay boundaries, repeated inputs, and saved versions"):format(device))
end

return replay
