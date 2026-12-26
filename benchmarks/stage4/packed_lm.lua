-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Small packed-document language-model workload: intra-document causal masks,
-- training loss decrease, and cross-document isolation with negative control.
-- Usage: luajit benchmarks/stage4/packed_lm.lua [cpu|cuda]

local sm = require("snowmoon")
local llama = require("examples.llama.llama_model")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")
local options = { device = device }
local vocabulary, width, heads, kv_heads, head_dim = 16, 16, 4, 2, 4
local intermediate, context, depth = 32, 8, 2
local steps, rate = 24, 0.03

local function tokens(values, shape)
    return sm.tensor(values, shape, { device = device, dtype = "int64" })
end

local model = llama.new(llama.config_from_hf({
    model_type = "llama", vocab_size = vocabulary, hidden_size = width,
    num_attention_heads = heads, num_key_value_heads = kv_heads, head_dim = head_dim,
    intermediate_size = intermediate, num_hidden_layers = depth,
    max_position_embeddings = context, context = context,
    rms_norm_eps = 1e-5, rope_theta = 10000, tie_word_embeddings = true,
}), device)
local optimizer = sm.optim.AdamW(model:parameters(), { lr = rate, weight_decay = 0.01 })

local packed, lengths, valid, document_ids = sm.data.pack_sequences({
    tokens({ 1, 2, 3 }, { 3 }),
    tokens({ 4, 5, 6, 7 }, { 4 }),
    tokens({ 8, 9, 10 }, { 3 }),
    tokens({ 11, 12, 13 }, { 3 }),
}, {
    length = 8, separator = 15, padding_value = 0,
    return_lengths = true, return_mask = true, return_document_ids = true,
})
assert(packed:shape()[1] == 2 and packed:shape()[2] == 8)
assert(lengths:get(1) == 8 and lengths:get(2) == 8 and valid:all():get())
assert(document_ids:get(1, 1) == 1 and document_ids:get(1, 8) == 2)
assert(document_ids:get(2, 1) == 2 and document_ids:get(2, 2) == 3 and document_ids:get(2, 8) == 4)

local inputs = packed:slice(2, 1, context - 1):contiguous()
local targets = packed:slice(2, 2, context):contiguous()
local input_documents = document_ids:slice(2, 1, context - 1):contiguous()
local target_documents = document_ids:slice(2, 2, context):contiguous()
local attention_mask = sm.data.document_mask(input_documents)
assert(attention_mask:shape()[1] == 2 and attention_mask:shape()[2] == 7 and attention_mask:shape()[3] == 7)

-- Document-aware next-token labels: mask cross-document targets, padding and
-- separator predictions (EOS supervision is tracked explicitly, not implicit).
local input_rows, target_rows = inputs:to("cpu"):to_table(), targets:to("cpu"):to_table()
local input_doc_rows, target_doc_rows = input_documents:to("cpu"):to_table(),
    target_documents:to("cpu"):to_table()
local label_values, active_targets = {}, 0
for row = 1, 2 do
    for position = 1, context - 1 do
        local target_id, input_document, target_document =
            tonumber(target_rows[row][position]), tonumber(input_doc_rows[row][position]),
            tonumber(target_doc_rows[row][position])
        if target_document ~= 0 and target_document == input_document and target_id ~= 15 then
            label_values[#label_values + 1], active_targets = target_id, active_targets + 1
        else
            label_values[#label_values + 1] = 0
        end
    end
end
assert(active_targets == 9, "unexpected active packed target count")
local labels = tokens(label_values, { 2, context - 1 })

local function loss_for()
    local logits = model(inputs, { attention_mask = attention_mask })
    return sm.nn.cross_entropy(logits:reshape({ 2 * (context - 1), vocabulary }),
        labels:reshape({ 2 * (context - 1) }), { ignore_index = 0 })
end

local initial = sm.no_grad(function() return loss_for():get() end)
for _ = 1, steps do
    optimizer:zero_grad()
    local loss = loss_for()
    assert(loss:get() == loss:get() and loss:get() < math.huge, "packed LM loss became non-finite")
    loss:backward()
    optimizer:step()
end
local final = sm.no_grad(function() return loss_for():get() end)
assert(final < initial, "packed LM loss did not decrease")

-- Perturb document one; document two logits must be unchanged with the mask and
-- must change without it (negative control for cross-document attention).
local row = tokens({ 1, 2, 3, 15, 4, 5, 6, 7 }, { 1, 8 })
local changed = tokens({ 8, 9, 10, 15, 4, 5, 6, 7 }, { 1, 8 })
local row_ids = document_ids:slice(1, 1, 1)
local row_mask = sm.data.document_mask(row_ids)
local masked = sm.no_grad(function() return model(row, { attention_mask = row_mask }) end)
local masked_changed = sm.no_grad(function() return model(changed, { attention_mask = row_mask }) end)
local isolation_error = (masked:slice(2, 5, 8):cast("float32")
    - masked_changed:slice(2, 5, 8):cast("float32")):abs():max():get()
local tolerance = device == "cuda" and 2e-4 or 2e-5
assert(isolation_error <= tolerance, "packed LM leaked across documents: " .. isolation_error)
local unmasked = sm.no_grad(function() return model(row) end)
local unmasked_changed = sm.no_grad(function() return model(changed) end)
local leak = (unmasked:slice(2, 5, 8):cast("float32")
    - unmasked_changed:slice(2, 5, 8):cast("float32")):abs():max():get()
assert(leak > 1e-4, "unmasked packed LM negative control did not leak")

print(("STAGE4 packed_lm_result passed=true device=%s steps=%d active_targets=%d initial_loss=%.9g final_loss=%.9g isolation_error=%.9g unmasked_leak=%.9g tolerance=%g")
    :format(device, steps, active_targets, initial, final, isolation_error, leak, tolerance))
