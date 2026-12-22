-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local TinyGPT = require("examples.tiny_gpt.tiny_gpt_model")
local device = arg[1] or "cpu"

require("tests.nn.embedding_test")(device)
require("tests.nn.layer_norm_test")(device)
require("tests.nn.rms_norm_test")(device)
require("tests.nn.batch_norm_test")(device)
require("tests.nn.attention_test")(device)
require("tests.nn.scaled_dot_product_attention_test")(device)
require("tests.nn.rope_test")(device)
require("tests.ops.composites.softmax_test")(device)
require("tests.nn.dropout_test")(device)
require("tests.ops.composites.gelu_test")(device)
require("tests.ops.primitives.silu_test")(device)
require("tests.data.shakespeare")

local model = TinyGPT(3, 4, 8, 2, device)
local input = sm.indices({ 1, 2, 3, 1, 2, 3, 1, 2 }, { 2, 4 }, { device = device })
local expected = sm.indices({ 2, 3, 1, 2, 3, 1, 2, 3 }, nil, { device = device })
local parameters = model:parameters()
local optimizer = sm.optim.AdamW(parameters, { lr = 0.02 })
local function loss()
    return sm.nn.cross_entropy(model(input):reshape({ 8, 3 }), expected)
end
local initial = sm.no_grad(loss):get()
for _ = 1, 8 do
    optimizer:zero_grad()
    loss():backward()
    for _, parameter in ipairs(parameters) do
        assert(parameter.grad and parameter:device() == device, "model parameter is disconnected or on the wrong device")
    end
    optimizer:step()
end
assert(sm.no_grad(loss):get() < 0.5 * initial, "tiny GPT failed to learn its next-token fixture")
print("PASS " .. device .. " Transformer layers, numerical gradients, causal masking, and training smoke test")
