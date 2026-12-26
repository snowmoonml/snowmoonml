-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local fixture = require("tests.fixtures.packed_documents")
local llama = require("examples.llama.llama_model")

local device = arg[1] or "cpu"
local tolerance = device == "cuda" and 2e-4 or 2e-5
local options = { device = device }

local function tensor(values, shape, dtype)
    return sm.tensor(values, shape, { device = device, dtype = dtype or "float32" })
end

local function close(left, right, tolerance, message)
    local error = (left - right):abs():max():get()
    assert(error <= tolerance, (message or "tensor mismatch") .. ": " .. error)
end

local function deterministic_values(count, offset)
    local values = {}
    for index = 1, count do
        values[index] = (((index + offset) * 13) % 29 - 14) / 7
    end
    return values
end

for _, case in ipairs(fixture.attention_cases) do
    local ids = tensor(case.doc_ids, case.doc_ids_shape, "int64")
    local query = tensor(case.query, case.query_shape)
    local key = tensor(case.key, case.key_shape)
    local value = tensor(case.value, case.value_shape)
    local expected = tensor(case.expected, case.expected_shape)
    local actual = sm.nn.scaled_dot_product_attention(query, key, value, {
        causal = true, attention_mask = sm.data.document_mask(ids),
    })
    close(actual, expected, tolerance, "packed document SDPA fixture")
end

local ids = tensor({ 1, 1, 1, 2, 2, 0 }, { 1, 6 }, "int64")
local mask = sm.data.document_mask(ids)
local base = tensor(deterministic_values(36, 0), { 1, 6, 6 })
local probe = tensor(deterministic_values(36, 3), { 1, 6, 6 })

do
    local layer = sm.nn.Attention(6, { heads = 2, context = 6, seed = 177, device = device })
    local expected = sm.no_grad(function() return layer(base, { attention_mask = mask }) end)
    local first = sm.no_grad(function() return layer(base:slice(2, 1, 3)) end)
    local second = sm.no_grad(function() return layer(base:slice(2, 4, 5)) end)
    close(expected:slice(2, 1, 3), first, tolerance, "document one matches independent attention")
    close(expected:slice(2, 4, 5), second, tolerance, "document two matches independent attention")
    assert(expected:slice(2, 6, 6):abs():max():get() <= tolerance, "padding row must be zero")

    local grad_packed = sm.grad(function(value)
        return (layer(value, { attention_mask = mask }) * probe):sum()
    end)(base:detach())
    local grad_first = sm.grad(function(value)
        return (layer(value) * probe:slice(2, 1, 3)):sum()
    end)(base:slice(2, 1, 3):detach())
    local grad_second = sm.grad(function(value)
        return (layer(value) * probe:slice(2, 4, 5)):sum()
    end)(base:slice(2, 4, 5):detach())
    close(grad_packed:slice(2, 1, 3), grad_first, tolerance, "document one gradient")
    close(grad_packed:slice(2, 4, 5), grad_second, tolerance, "document two gradient")
    assert(grad_packed:slice(2, 6, 6):abs():max():get() <= tolerance, "padding gradient must be zero")

    local cache = sm.nn.KVCache({ batch = 1, heads = 2, capacity = 6,
        key_depth = 3, value_depth = 3, device = device })
    local ranges = { { 1, 2 }, { 3, 3 }, { 4, 4 }, { 5, 5 }, { 6, 6 } }
    local chunks = {}
    sm.no_grad(function()
        for _, range in ipairs(ranges) do
            local first, last = range[1], range[2]
            chunks[#chunks + 1] = layer(base:slice(2, first, last), {
                cache = cache,
                attention_mask = mask:slice(2, first, last):slice(3, 1, last),
            })
        end
    end)
    close(sm.concat(chunks, 2), expected, tolerance, "cached document mask parity")
    assert(cache:length() == 6)

    local bidirectional = sm.nn.Attention(4, { heads = 2, context = 4, seed = 178,
        device = device, causal = false })
    local pair_ids = tensor({ 1, 1, 2, 0 }, { 1, 4 }, "int64")
    local pair_mask = sm.data.document_mask(pair_ids, { causal = false })
    local pair_input = tensor(deterministic_values(16, 5), { 1, 4, 4 })
    local pair_output = sm.no_grad(function()
        return bidirectional(pair_input, { attention_mask = pair_mask })
    end)
    close(pair_output:slice(2, 1, 2),
        sm.no_grad(function() return bidirectional(pair_input:slice(2, 1, 2)) end), tolerance,
        "bidirectional document one")
    close(pair_output:slice(2, 3, 3),
        sm.no_grad(function() return bidirectional(pair_input:slice(2, 3, 3)) end), tolerance,
        "bidirectional document two")
    assert(pair_output:slice(2, 4, 4):abs():max():get() <= tolerance, "bidirectional padding row")

    local bf_layer = sm.nn.Attention(6, { heads = 2, context = 6, seed = 179, device = device })
    local bf_base = base:cast("bfloat16")
    local bf_expected = sm.no_grad(function() return bf_layer(bf_base, { attention_mask = mask }) end)
    assert(bf_expected:dtype() == "bfloat16")
    local bf_first = sm.no_grad(function() return bf_layer(bf_base:slice(2, 1, 3)) end)
    local bf_second = sm.no_grad(function() return bf_layer(bf_base:slice(2, 4, 5)) end)
    close(bf_expected:slice(2, 1, 3):cast("float32"), bf_first:cast("float32"), 1e-2,
        "BF16 document one")
    close(bf_expected:slice(2, 4, 5):cast("float32"), bf_second:cast("float32"), 1e-2,
        "BF16 document two")
    assert(bf_expected:slice(2, 6, 6):cast("float32"):abs():max():get() <= 1e-2, "BF16 padding row")
end

do
    local config = llama.config_from_hf({
        model_type = "llama", vocab_size = 12, hidden_size = 8, num_attention_heads = 2,
        num_key_value_heads = 1, head_dim = 4, intermediate_size = 16, num_hidden_layers = 2,
        max_position_embeddings = 6, context = 6, rms_norm_eps = 1e-5, rope_theta = 10000,
        tie_word_embeddings = true,
    })
    local model = llama.new(config, device)
    local original = sm.indices({ 1, 2, 3, 4, 5, 6 }, { 1, 6 }, { device = device, dtype = "int64" })
    local changed = sm.indices({ 7, 8, 9, 4, 5, 6 }, { 1, 6 }, { device = device, dtype = "int64" })
    local masked = sm.no_grad(function() return model(original, { attention_mask = mask }) end)
    local masked_changed = sm.no_grad(function() return model(changed, { attention_mask = mask }) end)
    local mask_error = (masked:slice(2, 4, 5) - masked_changed:slice(2, 4, 5)):abs():max():get()
    assert(mask_error <= tolerance, "cross-document attention leaked into Llama logits: " .. mask_error)
    local unmasked = sm.no_grad(function() return model(original) end)
    local unmasked_changed = sm.no_grad(function() return model(changed) end)
    local leak = (unmasked:slice(2, 4, 5) - unmasked_changed:slice(2, 4, 5)):abs():max():get()
    assert(leak > 1e-5, "unmasked negative control did not observe cross-document attention")
    check.fails("unknown Llama forward option", function()
        model(original, { bogus = true })
    end)
end

do
    -- Paired packed-vs-unpacked LM loss, gradient, and AdamW update parity with
    -- reset positions, document masks, and explicit boundary-target masking.
    local config = llama.config_from_hf({
        model_type = "llama", vocab_size = 12, hidden_size = 8, num_attention_heads = 2,
        num_key_value_heads = 1, head_dim = 4, intermediate_size = 16, num_hidden_layers = 2,
        max_position_embeddings = 10, context = 10, rms_norm_eps = 1e-5, rope_theta = 10000,
        tie_word_embeddings = true,
    })
    local separator, vocabulary = 9, 12
    local packed, document_ids = sm.data.pack_sequences({
        tensor({ 1, 2, 3, 4 }, { 4 }, "int64"),
        tensor({ 5, 6, 7, 8 }, { 4 }, "int64"),
    }, {
        length = 10, separator = separator, padding_value = 0, return_document_ids = true,
        return_position_ids = true,
    })
    local inputs = packed:slice(2, 1, 9):contiguous()
    local targets = packed:slice(2, 2, 10):contiguous()
    local input_docs = document_ids:slice(2, 1, 9):contiguous()
    local target_docs = document_ids:slice(2, 2, 10):contiguous()
    local attention_mask = sm.data.document_mask(input_docs)
    local packed_positions = tensor({ 0, 1, 2, 3, 4, 0, 1, 2, 3 }, { 1, 9 }, "int64")
    local input_table, target_table = inputs:to("cpu"):to_table()[1], targets:to("cpu"):to_table()[1]
    local input_doc_table, target_doc_table = input_docs:to("cpu"):to_table()[1],
        target_docs:to("cpu"):to_table()[1]
    local labels_values = {}
    local active = 0
    for position = 1, 9 do
        local token, input_doc, target_doc =
            tonumber(target_table[position]), tonumber(input_doc_table[position]),
            tonumber(target_doc_table[position])
        if target_doc ~= 0 and target_doc == input_doc and token ~= separator then
            labels_values[position], active = token, active + 1
        else
            labels_values[position] = 0
        end
    end
    assert(active == 6, "packed target mask should keep six within-document targets")
    local labels = sm.indices(labels_values, { 9 }, { device = device, dtype = "int64" })
    local function packed_loss(model)
        local logits = model(inputs, { attention_mask = attention_mask, position_ids = packed_positions })
        return sm.nn.cross_entropy(logits:reshape({ 9, vocabulary }), labels, { ignore_index = 0 })
    end
    local doc1, doc2 = tensor({ 1, 2, 3, 4 }, { 1, 4 }, "int64"), tensor({ 5, 6, 7, 8 }, { 1, 4 }, "int64")
    local positions = tensor({ 0, 1, 2, 3 }, { 1, 4 }, "int64")
    local unpacked_targets = sm.indices({ 2, 3, 4, 6, 7, 8 }, { 6 }, { device = device, dtype = "int64" })
    local function unpacked_loss(model)
        local first = model(doc1, { position_ids = positions }):slice(2, 1, 3)
        local second = model(doc2, { position_ids = positions }):slice(2, 1, 3)
        local logits = sm.concat({ first, second }, 2):reshape({ 6, vocabulary })
        return sm.nn.cross_entropy(logits, unpacked_targets)
    end
    local model = llama.new(config, device)
    local packed_value = sm.no_grad(function() return packed_loss(model):get() end)
    local unpacked_value = sm.no_grad(function() return unpacked_loss(model):get() end)
    assert(math.abs(packed_value - unpacked_value) <= tolerance,
        "packed and unpacked losses differ: " .. packed_value .. " vs " .. unpacked_value)
    model:zero_grad()
    packed_loss(model):backward()
    local packed_grads = {}
    for name, parameter in model:named_parameters() do packed_grads[name] = parameter.grad:detach():clone() end
    model:zero_grad()
    unpacked_loss(model):backward()
    for name, parameter in model:named_parameters() do
        close(parameter.grad, packed_grads[name], tolerance, "packed/unpacked gradient " .. name)
    end
    local packed_model, unpacked_model = llama.new(config, device), llama.new(config, device)
    local packed_optimizer = sm.optim.AdamW(packed_model:parameters(), { lr = 0.01, weight_decay = 0.01 })
    local unpacked_optimizer = sm.optim.AdamW(unpacked_model:parameters(), { lr = 0.01, weight_decay = 0.01 })
    for _ = 1, 2 do
        packed_optimizer:zero_grad()
        unpacked_optimizer:zero_grad()
        packed_loss(packed_model):backward()
        unpacked_loss(unpacked_model):backward()
        packed_optimizer:step()
        unpacked_optimizer:step()
    end
    local unpacked_params = {}
    for name, parameter in unpacked_model:named_parameters() do unpacked_params[name] = parameter end
    for name, parameter in packed_model:named_parameters() do
        close(parameter, unpacked_params[name], tolerance, "packed/unpacked AdamW parameter " .. name)
    end
    -- Negative control: supervising the cross-document boundary changes the loss.
    local boundary_labels = {}
    for position = 1, 9 do boundary_labels[position] = labels_values[position] end
    boundary_labels[4] = 5 -- input separator belongs to document one, target token five starts document two
    local boundary = sm.no_grad(function()
        local logits = model(inputs, { attention_mask = attention_mask, position_ids = packed_positions })
        return sm.nn.cross_entropy(logits:reshape({ 9, vocabulary }),
            sm.indices(boundary_labels, { 9 }, { device = device, dtype = "int64" }),
            { ignore_index = 0 }):get()
    end)
    assert(math.abs(boundary - packed_value) > 1e-4,
        "cross-document boundary supervision must change the packed objective")
end

print("PASS " .. device .. " packed document attention, gradients, cache, BF16, noncausal, Llama mask, and packed LM parity")
