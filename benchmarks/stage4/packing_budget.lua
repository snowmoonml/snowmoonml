-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

-- Matched active-token packing decision probe: one packed sequence with document
-- isolation and reset positions against unpacked per-document sequences at the
-- same optimizer update and active-target counts.
-- Usage: luajit benchmarks/stage4/packing_budget.lua [cpu|cuda] [CORPUS [UPDATES [HOLDOUT_PAIRS [SEED]]]]

local sm = require("snowmoon")
local llama = require("examples.llama.llama_model")
local files = require("snowmoon.core.checkpoint_file")

local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "device must be cpu or cuda")
local corpus = arg[2]
local vocabulary, width, heads, kv_heads, head_dim = corpus and 256 or 16, 16, 4, 2, 4
local intermediate, context, depth = 32, 8, 2
local function positive_integer(index, default)
    if not arg[index] then return default end
    local value = tonumber(arg[index])
    assert(value and value >= 1 and value < 2^53 and value % 1 == 0, "expected a positive integer")
    return value
end
local steps, holdout_count, seed = positive_integer(3, 4), positive_integer(4, 1), positive_integer(5, 37)
assert(corpus or holdout_count == 1, "multiple held-out pairs require a corpus")
local rate = 0.03

local config = llama.config_from_hf({
    model_type = "llama", vocab_size = vocabulary, hidden_size = width,
    num_attention_heads = heads, num_key_value_heads = kv_heads, head_dim = head_dim,
    intermediate_size = intermediate, num_hidden_layers = depth,
    max_position_embeddings = context, context = context,
    rms_norm_eps = 1e-5, rope_theta = 10000, tie_word_embeddings = true, seed = seed,
})
local function tokens(values, shape)
    return sm.indices(values, shape, { device = device, dtype = "int64" })
end

-- Two documents with 3 + 2 active next-token targets. The packed arm resets
-- positions and isolates attention by document while masking the boundary target.
local packed_positions = tokens({ 1, 2, 3, 4, 1, 2 }, { 1, 6 })
local packed_documents = tokens({ 1, 1, 1, 1, 2, 2 }, { 1, 6 })
local packed_mask = sm.data.document_mask(packed_documents)
assert(packed_mask:shape()[1] == 1 and packed_mask:shape()[2] == 6 and packed_mask:shape()[3] == 6)
local unpacked_a_positions = tokens({ 1, 2, 3 }, { 1, 3 })
local unpacked_b_positions = tokens({ 1, 2 }, { 1, 2 })
local active_targets = 5
assert(3 + 2 == active_targets)

local function new_model()
    return llama.new(config, device)
end

local function example(a, b, c, d, e, f, g)
    return {
        packed_inputs = tokens({ a, b, c, d, e, f }, { 1, 6 }),
        packed_targets = tokens({ b, c, d, 0, f, g }, { 6 }),
        first_inputs = tokens({ a, b, c }, { 1, 3 }), first_targets = tokens({ b, c, d }, { 3 }),
        second_inputs = tokens({ e, f }, { 1, 2 }), second_targets = tokens({ f, g }, { 2 }),
    }
end

local train, held_out, identity = {}, {}, "synthetic"
local train_end, holdout_start = 0, 0
if corpus then
    local content = files.with_file(corpus, "rb", function(file) return assert(file:read("*a")) end)
    train_end = steps * 7
    holdout_start = math.floor(#content * 0.9) + 1
    assert(holdout_start > train_end and #content - holdout_start + 1 >= holdout_count * 7,
        "packing corpus is too short")
    identity = require("examples.data_fingerprint")(content)
    local function sample(start)
        local bytes = { content:byte(start, start + 6) }
        for index, byte in ipairs(bytes) do bytes[index] = byte + 1 end
        return example(unpack(bytes))
    end
    for index = 1, steps do train[index] = sample((index - 1) * 7 + 1) end
    local train_text = content:sub(1, train_end)
    local seen = {}
    for start = holdout_start, #content - 6, 7 do
        local first, second = content:sub(start, start + 3), content:sub(start + 4, start + 6)
        if not seen[first] and not seen[second] and not train_text:find(first, 1, true)
            and not train_text:find(second, 1, true) then
            seen[first], seen[second] = true, true
            held_out[#held_out + 1] = sample(start)
            if #held_out == holdout_count then break end
        end
    end
    assert(#held_out == holdout_count, "packing corpus has too few distinct held-out pairs")
else
    local fixture = example(1, 2, 3, 4, 5, 6, 7)
    for index = 1, steps do train[index] = fixture end
    held_out[1] = example(8, 9, 10, 11, 12, 13, 14)
end

local function packed_loss(model, batch)
    local logits = model(batch.packed_inputs, {
        position_ids = packed_positions, attention_mask = packed_mask,
    })
    return sm.nn.cross_entropy(logits:reshape({ 6, vocabulary }), batch.packed_targets,
        { ignore_index = 0 })
end

local function unpacked_loss(model, batch)
    local logits_a = model(batch.first_inputs, { position_ids = unpacked_a_positions })
    local loss_a = sm.nn.cross_entropy(logits_a:reshape({ 3, vocabulary }),
        batch.first_targets, { reduction = "sum" })
    local logits_b = model(batch.second_inputs, { position_ids = unpacked_b_positions })
    local loss_b = sm.nn.cross_entropy(logits_b:reshape({ 2, vocabulary }),
        batch.second_targets, { reduction = "sum" })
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
local function measure(loss, model, batch)
    local value = sm.no_grad(function() return loss(model, batch):get() end)
    assert(value == value and math.abs(value) < math.huge, "nonfinite packing loss")
    return value
end
packed_optimizer:zero_grad(); unpacked_optimizer:zero_grad()
local packed_initial = measure(packed_loss, packed_model, train[1])
local unpacked_initial = measure(unpacked_loss, unpacked_model, train[1])
local held_out_initial = 0
for _, batch in ipairs(held_out) do
    held_out_initial = held_out_initial + measure(unpacked_loss, unpacked_model, batch)
end
held_out_initial = held_out_initial / #held_out
assert(math.abs(packed_initial - unpacked_initial) <= tolerance,
    "packed and unpacked initial losses differ")
packed_loss(packed_model, train[1]):backward()
local packed_gradients = collect_gradients(packed_model)
unpacked_loss(unpacked_model, train[1]):backward()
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
for _, batch in ipairs(train) do
    packed_optimizer:zero_grad()
    packed_loss(packed_model, batch):backward()
    packed_optimizer:step()
    unpacked_optimizer:zero_grad()
    unpacked_loss(unpacked_model, batch):backward()
    unpacked_optimizer:step()
end
local packed_final = measure(packed_loss, packed_model, train[1])
local unpacked_final = measure(unpacked_loss, unpacked_model, train[1])
assert(packed_final < packed_initial and unpacked_final < unpacked_initial,
    "packing budget loss did not decrease")
assert(math.abs(packed_final - unpacked_final) <= 4 * tolerance,
    "packed and unpacked updates diverged at matched active targets")

local packed_held_out, unpacked_held_out, held_out_error = 0, 0, 0
for _, batch in ipairs(held_out) do
    local packed = measure(packed_loss, packed_model, batch)
    local unpacked = measure(unpacked_loss, unpacked_model, batch)
    packed_held_out = packed_held_out + packed
    unpacked_held_out = unpacked_held_out + unpacked
    held_out_error = math.max(held_out_error, math.abs(packed - unpacked))
end
assert(held_out_error <= 4 * tolerance, "packing changed a held-out loss outside the numerical tolerance")

print(("STAGE4 packing_budget_result passed=true device=%s steps=%d active_targets=%d max_gradient_error=%.9g packed_initial_loss=%.9g unpacked_initial_loss=%.9g packed_final_loss=%.9g unpacked_final_loss=%.9g tolerance=%g")
    :format(device, steps, active_targets, max_gradient_error, packed_initial, unpacked_initial,
        packed_final, unpacked_final, tolerance))
print(("STAGE4 packing_budget_held_out dataset_identity=%s packed_updates=%d unpacked_updates=%d "
    .. "packed_active_targets=%d unpacked_active_targets=%d held_out_active_targets=%d "
    .. "held_out_initial_loss=%.9g packed_held_out_loss=%.9g unpacked_held_out_loss=%.9g held_out_error=%.9g "
    .. "seed=%d held_out_pairs=%d train_last_byte=%d holdout_first_byte=%d")
    :format(identity, steps, steps, steps * active_targets, steps * active_targets, #held_out * active_targets,
        held_out_initial, packed_held_out / #held_out, unpacked_held_out / #held_out, held_out_error,
        seed, #held_out, train_end, holdout_start))
