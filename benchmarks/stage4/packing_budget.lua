-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Matched active-token packing decision probe: one packed sequence with document
-- isolation and reset positions against unpacked per-document sequences at the
-- same optimizer update and active-target counts.
-- Usage: luajit benchmarks/stage4/packing_budget.lua [cpu|cuda]

local sm = require("snowmoon")
local llama = require("examples.llama.llama_model")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")
local options = { device = device }
local vocabulary, width, heads, kv_heads, head_dim = 16, 16, 4, 2, 4
local intermediate, context, depth = 32, 8, 2
local steps, rate = 4, 0.03

local config = llama.config_from_hf({
    model_type = "llama", vocab_size = vocabulary, hidden_size = width,
    num_attention_heads = heads, num_key_value_heads = kv_heads, head_dim = head_dim,
    intermediate_size = intermediate, num_hidden_layers = depth,
    max_position_embeddings = context, context = context,
    rms_norm_eps = 1e-5, rope_theta = 10000, tie_word_embeddings = true, seed = 37,
})
local function tokens(values, shape)
    return sm.indices(values, shape, { device = device, dtype = "int64" })
end

-- Two documents with 3 + 2 active next-token targets. The packed arm resets
-- positions and isolates attention by document while masking the boundary target.
local packed_inputs = tokens({ 1, 2, 3, 4, 5, 6 }, { 1, 6 })
local packed_targets = tokens({ 2, 3, 4, 0, 6, 7 }, { 1, 6 })
local packed_positions = tokens({ 1, 2, 3, 4, 1, 2 }, { 1, 6 })
local packed_documents = tokens({ 1, 1, 1, 1, 2, 2 }, { 1, 6 })
local packed_mask = sm.data.document_mask(packed_documents)
assert(packed_mask:shape()[1] == 1 and packed_mask:shape()[2] == 6 and packed_mask:shape()[3] == 6)
local unpacked_a_inputs, unpacked_a_targets = tokens({ 1, 2, 3 }, { 1, 3 }), tokens({ 2, 3, 4 }, { 1, 3 })
local unpacked_a_positions = tokens({ 1, 2, 3 }, { 1, 3 })
local unpacked_b_inputs, unpacked_b_targets = tokens({ 5, 6 }, { 1, 2 }), tokens({ 6, 7 }, { 1, 2 })
local unpacked_b_positions = tokens({ 1, 2 }, { 1, 2 })
local active_targets = 5
assert(3 + 2 == active_targets)

local function new_model()
    return llama.new(config, device)
end

local function packed_loss(model)
    local logits = model(packed_inputs, {
        position_ids = packed_positions, attention_mask = packed_mask,
    })
    return sm.nn.cross_entropy(logits:reshape({ 6, vocabulary }), packed_targets:reshape({ 6 }),
        { ignore_index = 0 })
end

local function unpacked_loss(model)
    local logits_a = model(unpacked_a_inputs, { position_ids = unpacked_a_positions })
    local loss_a = sm.nn.cross_entropy(logits_a:reshape({ 3, vocabulary }),
        unpacked_a_targets:reshape({ 3 }), { reduction = "sum" })
    local logits_b = model(unpacked_b_inputs, { position_ids = unpacked_b_positions })
    local loss_b = sm.nn.cross_entropy(logits_b:reshape({ 2, vocabulary }),
        unpacked_b_targets:reshape({ 2 }), { reduction = "sum" })
    return (loss_a + loss_b) / active_targets
end

local packed_model, unpacked_model = new_model(), new_model()
local packed_optimizer = sm.optim.AdamW(packed_model:parameters(), { lr = rate, weight_decay = 0.01 })
local unpacked_optimizer = sm.optim.AdamW(unpacked_model:parameters(), { lr = rate, weight_decay = 0.01 })

local function collect_gradients(model)
    local values = {}
    for name, parameter in model:named_parameters() do values[name] = parameter.grad end
    return values
end

local tolerance = device == "cuda" and 2e-4 or 2e-5
packed_optimizer:zero_grad(); unpacked_optimizer:zero_grad()
local packed_initial = sm.no_grad(function() return packed_loss(packed_model):get() end)
local unpacked_initial = sm.no_grad(function() return unpacked_loss(unpacked_model):get() end)
assert(math.abs(packed_initial - unpacked_initial) <= tolerance,
    "packed and unpacked initial losses differ")
packed_loss(packed_model):backward()
local packed_gradients = collect_gradients(packed_model)
unpacked_loss(unpacked_model):backward()
local max_gradient_error = 0
for name, parameter in unpacked_model:named_parameters() do
    local left, right = packed_gradients[name], parameter.grad
    assert(left ~= nil and right ~= nil, "missing packing gradient for " .. name)
    local error_value = (left - right):abs():max():get()
    if error_value > max_gradient_error then max_gradient_error = error_value end
end
assert(max_gradient_error <= tolerance,
    "packed and unpacked gradients differ at matched active targets: " .. max_gradient_error)
packed_model, unpacked_model = new_model(), new_model()
packed_optimizer = sm.optim.AdamW(packed_model:parameters(), { lr = rate, weight_decay = 0.01 })
unpacked_optimizer = sm.optim.AdamW(unpacked_model:parameters(), { lr = rate, weight_decay = 0.01 })
for _ = 1, steps do
    packed_optimizer:zero_grad()
    packed_loss(packed_model):backward()
    packed_optimizer:step()
    unpacked_optimizer:zero_grad()
    unpacked_loss(unpacked_model):backward()
    unpacked_optimizer:step()
end
local packed_final = sm.no_grad(function() return packed_loss(packed_model):get() end)
local unpacked_final = sm.no_grad(function() return unpacked_loss(unpacked_model):get() end)
assert(packed_final < packed_initial and unpacked_final < unpacked_initial,
    "packing budget loss did not decrease")
assert(math.abs(packed_final - unpacked_final) <= 4 * tolerance,
    "packed and unpacked updates diverged at matched active targets")

print(("STAGE4 packing_budget_result passed=true device=%s steps=%d active_targets=%d max_gradient_error=%.9g packed_initial_loss=%.9g unpacked_initial_loss=%.9g packed_final_loss=%.9g unpacked_final_loss=%.9g tolerance=%g")
    :format(device, steps, active_targets, max_gradient_error, packed_initial, unpacked_initial,
        packed_final, unpacked_final, tolerance))
