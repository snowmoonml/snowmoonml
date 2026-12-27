-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local llama = require("examples.llama.llama_model")
local distributed = sm.distributed

local action = arg[1]
if action == "cpu" then
    check.fails("positive int32", function() distributed.init({ id = "", rank = 0, size = 0 }) end)
    check.fails("distributed rank", function() distributed.init({ id = "", rank = 2, size = 2 }) end)
    check.fails("rendezvous ID", function() distributed.init({ id = "bad", rank = 0, size = 2 }) end)
    print("PASS context parallel argument checks without loading NCCL")
    return
end
assert(action == "cuda", "expected cpu or cuda")
local path, rank, size = arg[2], assert(tonumber(arg[3])), assert(tonumber(arg[4] or "2"))
assert(size >= 1 and rank >= 0 and rank < size, "invalid context parallel rank arguments")

local id
if rank == 0 then
    id = distributed.unique_id()
    local file = assert(io.open(path .. ".tmp", "wb"))
    assert(file:write(id))
    assert(file:close())
    assert(os.rename(path .. ".tmp", path))
else
    local file = assert(io.open(path, "rb"))
    id = assert(file:read("*a"))
    file:close()
end
local group = distributed.init({ id = id, rank = rank, size = size })

local function make(values, shape, dtype, trainable)
    local value = sm.tensor(values, shape, { device = "cuda", dtype = dtype or "float32" })
    if trainable then value:requires_grad_() end
    return value
end

local function flat(value)
    return sm.no_grad(function() return value:to_table({ flat = true }) end)
end

local function same(actual, expected, tolerance, message)
    assert(actual ~= nil and expected ~= nil, message .. ": missing tensor")
    check.tensor(actual, expected:shape(), flat(expected), tolerance)
end

local function slice_values(value, start, stop, axis)
    return sm.no_grad(function() return value:slice(axis or 3, start, stop):contiguous():to_table({ flat = true }) end)
end

local function slice_tensor(value, start, stop, axis)
    return sm.no_grad(function() return value:slice(axis or 3, start, stop):contiguous() end)
end

local function fill_attention(batch, heads, time, depth, seed)
    local values = {}
    for b = 1, batch do
        for h = 1, heads do
            for t = 1, time do
                for d = 1, depth do
                    local index = (((b - 1) * heads + (h - 1)) * time + (t - 1)) * depth + d
                    values[#values + 1] = math.sin(index * 0.37 + seed * 1.1) * 0.7
                        + math.cos(index * 0.19 + seed * 0.7) * 0.4
                end
            end
        end
    end
    return values
end

local function manual_attention(query, key, value, causal, explicit_scale)
    local batch, heads, time, depth = unpack(query:shape())
    local kv_heads = key:shape()[2]
    local groups = math.floor(heads / kv_heads)
    local query5 = query:reshape({ batch, kv_heads, groups, time, depth })
    local key5 = key:reshape({ batch, kv_heads, 1, time, depth })
    local value5 = value:reshape({ batch, kv_heads, 1, time, depth })
    local scores = query5:matmul(key5:transpose(4, 5))
    scores = scores * (explicit_scale or 1 / math.sqrt(depth))
    if causal then
        local mask_values = {}
        for row = 1, time do
            for column = 1, time do mask_values[#mask_values + 1] = column <= row and 1 or 0 end
        end
        local mask = sm.tensor(mask_values, { 1, 1, 1, time, time },
            { device = query:device(), dtype = query:dtype() })
        scores = sm.where(mask, scores, scores * 0 - math.huge)
    end
    local weights = sm.softmax(scores, 5)
    return weights:matmul(value5):reshape({ batch, heads, time, depth })
end

local function document_values(batch, total_time)
    local values = {}
    for b = 1, batch do
        for t = 1, total_time do
            values[#values + 1] = (b == batch and t == total_time) and 0 or (math.floor((t - 1) / 2) + 1)
        end
    end
    return values
end

local function zigzag_positions(rank, size, local_time)
    local chunk = local_time / 2
    local result = {}
    for index = 1, chunk do result[#result + 1] = rank * chunk + index end
    local high = (2 * size - 1 - rank) * chunk + 1
    for index = 1, chunk do result[#result + 1] = high + index - 1 end
    return result
end

local function zigzag_selector(rank, size, local_time)
    return sm.indices(zigzag_positions(rank, size, local_time), { local_time },
        { device = "cuda", dtype = "int64" })
end

local function local_slice_tensor(value, selector, start, stop, axis)
    if selector then
        return sm.no_grad(function() return sm.index_select(value, axis or 3, selector):contiguous() end)
    end
    return slice_tensor(value, start, stop, axis)
end

local function local_slice_values(value, selector, start, stop, axis)
    if selector then
        return sm.no_grad(function()
            return sm.index_select(value, axis or 3, selector):contiguous():to_table({ flat = true })
        end)
    end
    return slice_values(value, start, stop, axis)
end

local function local_slice_differentiable(value, selector, start, stop, axis)
    if selector then
        return sm.index_select(value, axis or 3, selector):contiguous()
    end
    return value:slice(axis or 3, start, stop):contiguous()
end

local function attention_case(mode, dtype, causal, explicit_scale, scope, use_documents, partition)
    local batch, heads, kv_heads, local_time, depth = 2, 4, 2, 3, 4
    if partition == "zigzag" then local_time = 4 end
    local total_time = local_time * size
    local tolerance = dtype == "float64" and 2e-7 or 6e-4
    local full_q = make(fill_attention(batch, heads, total_time, depth, 1),
        { batch, heads, total_time, depth }, dtype, true)
    local full_k = make(fill_attention(batch, kv_heads, total_time, depth, 2),
        { batch, kv_heads, total_time, depth }, dtype, true)
    local full_v = make(fill_attention(batch, kv_heads, total_time, depth, 3),
        { batch, kv_heads, total_time, depth }, dtype, true)
    local full_w = make(fill_attention(batch, heads, total_time, depth, 4),
        { batch, heads, total_time, depth }, dtype, false)
    local global_documents
    if use_documents then
        global_documents = sm.indices(document_values(batch, total_time), { batch, total_time }, { device = "cuda" })
    end
    local config = { causal = causal }
    if explicit_scale then config.scale = 0.4 end
    if scope then
        config.window_size = scope.window_size
        config.sink_tokens = scope.sink_tokens
    end
    local serial_config = { causal = causal }
    if explicit_scale then serial_config.scale = 0.4 end
    if scope then
        serial_config.window_size = scope.window_size
        serial_config.sink_tokens = scope.sink_tokens
    end
    if global_documents then
        local document_mask = sm.data.document_mask(global_documents, { causal = false })
        if dtype == "float64" then document_mask = document_mask:cast("float64") end
        serial_config.attention_mask = document_mask
    end
    local serial_output = sm.nn.scaled_dot_product_attention(full_q, full_k, full_v, serial_config)
    local serial_loss = (serial_output * full_w):sum()
    serial_loss:backward()

    local start, stop = rank * local_time + 1, (rank + 1) * local_time
    local selector = partition == "zigzag" and zigzag_selector(rank, size, local_time) or nil
    local query = make(local_slice_values(full_q, selector, start, stop), { batch, heads, local_time, depth }, dtype, true)
    local key = make(local_slice_values(full_k, selector, start, stop), { batch, kv_heads, local_time, depth }, dtype, true)
    local value = make(local_slice_values(full_v, selector, start, stop), { batch, kv_heads, local_time, depth }, dtype, true)
    local weight = make(local_slice_values(full_w, selector, start, stop), { batch, heads, local_time, depth }, dtype, false)
    local cp_options = { mode = mode }
    if partition then cp_options.partition = partition end
    local cp = group:context_parallel(cp_options)
    local cp_config = { causal = config.causal }
    if explicit_scale then cp_config.scale = config.scale end
    if scope then
        cp_config.window_size, cp_config.sink_tokens = scope.window_size, scope.sink_tokens
    end
    if global_documents then
        cp_config.document_ids = local_slice_tensor(global_documents, selector, start, stop, 2)
    end
    local output = cp:attention(query, key, value, cp_config)
    local expected_output = local_slice_tensor(serial_output, selector, start, stop)
    same(output, expected_output, tolerance, mode .. " " .. dtype .. " output")
    local loss = (output * weight):sum()
    loss:backward()
    same(query.grad, local_slice_tensor(full_q.grad, selector, start, stop), tolerance, mode .. " query gradient")
    same(key.grad, local_slice_tensor(full_k.grad, selector, start, stop), tolerance, mode .. " key gradient")
    same(value.grad, local_slice_tensor(full_v.grad, selector, start, stop), tolerance, mode .. " value gradient")
end

local function attention_mask_case(mode, dtype, causal, scope, per_head, partition)
    local batch, heads, kv_heads, local_time, depth = 2, 4, 2, 3, 4
    if partition == "zigzag" then local_time = 4 end
    local total_time = local_time * size
    local tolerance = dtype == "float64" and 2e-7 or 6e-4
    local full_q = make(fill_attention(batch, heads, total_time, depth, 21),
        { batch, heads, total_time, depth }, dtype, true)
    local full_k = make(fill_attention(batch, kv_heads, total_time, depth, 22),
        { batch, kv_heads, total_time, depth }, dtype, true)
    local full_v = make(fill_attention(batch, kv_heads, total_time, depth, 23),
        { batch, kv_heads, total_time, depth }, dtype, true)
    local full_w = make(fill_attention(batch, heads, total_time, depth, 24),
        { batch, heads, total_time, depth }, dtype, false)
    local mask_values, mask_heads = {}, per_head and heads or 1
    for b = 1, batch do
        for h = 1, mask_heads do
            for q = 1, total_time do
                for k = 1, total_time do
                    local blocked = (q > 2 and k == 1) or (b == 2 and q < total_time and k == total_time)
                        or (per_head and h > 2 and q > 1 and k == 2)
                    mask_values[#mask_values + 1] = blocked and 1 or 0
                end
            end
        end
    end
    local user_mask = make(mask_values, { batch, mask_heads, total_time, total_time }, dtype, false)
    local serial_config = { causal = causal, attention_mask = user_mask }
    if scope then
        serial_config.window_size, serial_config.sink_tokens = scope.window_size, scope.sink_tokens
    end
    local serial_output = sm.nn.scaled_dot_product_attention(full_q, full_k, full_v, serial_config)
    local serial_loss = (serial_output * full_w):sum()
    serial_loss:backward()
    local start, stop = rank * local_time + 1, (rank + 1) * local_time
    local selector = partition == "zigzag" and zigzag_selector(rank, size, local_time) or nil
    local query = make(local_slice_values(full_q, selector, start, stop), { batch, heads, local_time, depth }, dtype, true)
    local key = make(local_slice_values(full_k, selector, start, stop), { batch, kv_heads, local_time, depth }, dtype, true)
    local value = make(local_slice_values(full_v, selector, start, stop), { batch, kv_heads, local_time, depth }, dtype, true)
    local weight = make(local_slice_values(full_w, selector, start, stop), { batch, heads, local_time, depth }, dtype, false)
    local cp_options = { mode = mode }
    if partition then cp_options.partition = partition end
    local cp = group:context_parallel(cp_options)
    local cp_config = { causal = causal, attention_mask = user_mask }
    if scope then
        cp_config.window_size, cp_config.sink_tokens = scope.window_size, scope.sink_tokens
    end
    local output = cp:attention(query, key, value, cp_config)
    same(output, local_slice_tensor(serial_output, selector, start, stop), tolerance, mode .. " user mask output")
    local loss = (output * weight):sum()
    loss:backward()
    same(query.grad, local_slice_tensor(full_q.grad, selector, start, stop), tolerance, mode .. " user mask query gradient")
    same(key.grad, local_slice_tensor(full_k.grad, selector, start, stop), tolerance, mode .. " user mask key gradient")
    same(value.grad, local_slice_tensor(full_v.grad, selector, start, stop), tolerance, mode .. " user mask value gradient")
end

local function attention_bias_case(mode, dtype, causal, per_head, partition)
    local batch, heads, kv_heads, local_time, depth = 2, 4, 2, 3, 4
    if partition == "zigzag" then local_time = 4 end
    local total_time = local_time * size
    local tolerance = dtype == "float64" and 2e-7 or 6e-4
    local full_q = make(fill_attention(batch, heads, total_time, depth, 31),
        { batch, heads, total_time, depth }, dtype, true)
    local full_k = make(fill_attention(batch, kv_heads, total_time, depth, 32),
        { batch, kv_heads, total_time, depth }, dtype, true)
    local full_v = make(fill_attention(batch, kv_heads, total_time, depth, 33),
        { batch, kv_heads, total_time, depth }, dtype, true)
    local full_w = make(fill_attention(batch, heads, total_time, depth, 34),
        { batch, heads, total_time, depth }, dtype, false)
    local bias_values, bias_heads = {}, per_head and heads or 1
    for b = 1, batch do
        for h = 1, bias_heads do
            for q = 1, total_time do
                for k = 1, total_time do
                    bias_values[#bias_values + 1] = (q - k) * 0.03 + (h % 3) * 0.05 + b * 0.02
                end
            end
        end
    end
    local bias_shape = { batch, bias_heads, total_time, total_time }
    local full_bias = make(bias_values, bias_shape, dtype, false)
    local serial_output = sm.nn.scaled_dot_product_attention(full_q, full_k, full_v,
        { causal = causal, bias = full_bias })
    local serial_loss = (serial_output * full_w):sum()
    serial_loss:backward()
    local start, stop = rank * local_time + 1, (rank + 1) * local_time
    local selector = partition == "zigzag" and zigzag_selector(rank, size, local_time) or nil
    local local_bias = make(bias_values, bias_shape, dtype, true)
    local local_output = sm.nn.scaled_dot_product_attention(full_q:detach(), full_k:detach(),
        full_v:detach(), { causal = causal, bias = local_bias })
    local selected_output = local_slice_differentiable(local_output, selector, start, stop)
    local selected_weight = local_slice_tensor(full_w, selector, start, stop)
    local local_loss = (selected_output * selected_weight):sum()
    local_loss:backward()
    local query = make(local_slice_values(full_q, selector, start, stop), { batch, heads, local_time, depth }, dtype, true)
    local key = make(local_slice_values(full_k, selector, start, stop), { batch, kv_heads, local_time, depth }, dtype, true)
    local value = make(local_slice_values(full_v, selector, start, stop), { batch, kv_heads, local_time, depth }, dtype, true)
    local weight = make(local_slice_values(full_w, selector, start, stop), { batch, heads, local_time, depth }, dtype, false)
    local cp_options = { mode = mode }
    if partition then cp_options.partition = partition end
    local cp = group:context_parallel(cp_options)
    local cp_bias = make(bias_values, bias_shape, dtype, true)
    local output = cp:attention(query, key, value, { causal = causal, attention_bias = cp_bias })
    same(output, local_slice_tensor(serial_output, selector, start, stop), tolerance, mode .. " attention_bias output")
    local loss = (output * weight):sum()
    loss:backward()
    same(query.grad, local_slice_tensor(full_q.grad, selector, start, stop), tolerance, mode .. " attention_bias query gradient")
    same(key.grad, local_slice_tensor(full_k.grad, selector, start, stop), tolerance, mode .. " attention_bias key gradient")
    same(value.grad, local_slice_tensor(full_v.grad, selector, start, stop), tolerance, mode .. " attention_bias value gradient")
    assert(cp_bias.grad ~= nil and cp_bias.grad:dtype() == local_bias.grad:dtype(), mode .. " attention_bias gradient missing")
    same(cp_bias.grad, local_bias.grad, tolerance, mode .. " attention_bias bias gradient")
end

local function attention_dropout_case(mode, dtype, causal, partition)
    local batch, heads, kv_heads, local_time, depth = 2, 4, 2, 3, 4
    if partition == "zigzag" then local_time = 4 end
    local total_time = local_time * size
    local tolerance = dtype == "float64" and 5e-6 or 4e-4
    local full_q = make(fill_attention(batch, heads, total_time, depth, 61),
        { batch, heads, total_time, depth }, dtype, false)
    local full_k = make(fill_attention(batch, kv_heads, total_time, depth, 62),
        { batch, kv_heads, total_time, depth }, dtype, false)
    local full_v = make(fill_attention(batch, kv_heads, total_time, depth, 63),
        { batch, kv_heads, total_time, depth }, dtype, false)
    local full_w = make(fill_attention(batch, heads, total_time, depth, 64),
        { batch, heads, total_time, depth }, dtype, false)
    local start, stop = rank * local_time + 1, (rank + 1) * local_time
    local selector = partition == "zigzag" and zigzag_selector(rank, size, local_time) or nil
    local query = make(local_slice_values(full_q, selector, start, stop), { batch, heads, local_time, depth }, dtype, true)
    local key = make(local_slice_values(full_k, selector, start, stop), { batch, kv_heads, local_time, depth }, dtype, true)
    local value = make(local_slice_values(full_v, selector, start, stop), { batch, kv_heads, local_time, depth }, dtype, true)
    local weight = make(local_slice_values(full_w, selector, start, stop), { batch, heads, local_time, depth }, dtype, false)
    local cp_options = { mode = mode }
    if partition then cp_options.partition = partition end
    local cp = group:context_parallel(cp_options)
    local options = { causal = causal, dropout = 0.25, seed = 913 }
    local output = cp:attention(query, key, value, options)
    assert(output:dtype() == dtype and output:isfinite():all():get(), mode .. " dropout output metadata")
    local repeated = cp:attention(query, key, value, options)
    same(output, repeated, tolerance, mode .. " dropout deterministic replay")
    local different = cp:attention(query, key, value, { causal = causal, dropout = 0.25, seed = 914 })
    assert((output - different):abs():max():get() > 1e-4, mode .. " dropout seed did not change output")
    if mode == "all_gather" then
        local reference
        if partition == "zigzag" then
            local full_reference = sm.nn.scaled_dot_product_attention(full_q, full_k, full_v,
                { causal = causal, dropout = 0.25, seed = 913 })
            reference = local_slice_tensor(full_reference, selector, start, stop)
        else
            reference = sm.nn.scaled_dot_product_attention(
                make(slice_values(full_q, start, stop), { batch, heads, local_time, depth }, dtype, false),
                full_k, full_v,
                { causal = causal, query_offset = causal and (start - 1) or nil, dropout = 0.25, seed = 913 })
        end
        same(output, reference, tolerance, "all_gather dropout SDPA parity")
    end
    local loss = (output * weight):sum()
    loss:backward()
    assert(query.grad and query.grad:dtype() == dtype and query.grad:isfinite():all():get(),
        mode .. " dropout query gradient")
    assert(key.grad and key.grad:dtype() == dtype and key.grad:isfinite():all():get(),
        mode .. " dropout key gradient")
    assert(value.grad and value.grad:dtype() == dtype and value.grad:isfinite():all():get(),
        mode .. " dropout value gradient")
    -- Deterministic masks make directional finite differences comparable.
    local direction_values, direction =
        fill_attention(batch, heads, local_time, depth, 65), nil
    direction = make(direction_values, { batch, heads, local_time, depth }, dtype, false)
    local analytic = (query.grad * direction):sum():get()
    local function evaluate_query(offset)
        local values = {}
        local flat_q = local_slice_values(full_q, selector, start, stop)
        local flat_d = direction_values
        for index = 1, #flat_q do values[index] = flat_q[index] + offset * flat_d[index] end
        local changed = make(values, { batch, heads, local_time, depth }, dtype, false)
        local produced = cp:attention(changed, key:detach(), value:detach(), options)
        return ((produced * weight):sum():get())
    end
    local step = dtype == "float64" and 1e-6 or 1e-2
    local numeric = (evaluate_query(step) - evaluate_query(-step)) / (2 * step)
    assert(math.abs(analytic - numeric) <= (dtype == "float64" and 2e-4 or 4e-2),
        mode .. " dropout query gradient differs from finite difference: "
            .. tostring(analytic) .. " vs " .. tostring(numeric))
end

local function long_sequence_case()
    local batch, heads, kv_heads, local_time, depth = 1, 2, 1, 256, 16
    local total_time = local_time * size
    local tolerance = 1.5e-3
    local full_q = make(fill_attention(batch, heads, total_time, depth, 11),
        { batch, heads, total_time, depth }, "float32", true)
    local full_k = make(fill_attention(batch, kv_heads, total_time, depth, 12),
        { batch, kv_heads, total_time, depth }, "float32", true)
    local full_v = make(fill_attention(batch, kv_heads, total_time, depth, 13),
        { batch, kv_heads, total_time, depth }, "float32", true)
    local full_w = make(fill_attention(batch, heads, total_time, depth, 14),
        { batch, heads, total_time, depth }, "float32", false)
    local serial_output = sm.nn.scaled_dot_product_attention(full_q, full_k, full_v, { causal = true })
    local serial_loss = (serial_output * full_w):sum()
    serial_loss:backward()
    local start, stop = rank * local_time + 1, (rank + 1) * local_time
    local query = make(slice_values(full_q, start, stop), { batch, heads, local_time, depth }, "float32", true)
    local key = make(slice_values(full_k, start, stop), { batch, kv_heads, local_time, depth }, "float32", true)
    local value = make(slice_values(full_v, start, stop), { batch, kv_heads, local_time, depth }, "float32", true)
    local weight = make(slice_values(full_w, start, stop), { batch, heads, local_time, depth }, "float32", false)
    local cp = group:context_parallel({ mode = "ring" })
    local output = cp:attention(query, key, value, { causal = true })
    same(output, slice_tensor(serial_output, start, stop), tolerance, "long sequence ring output")
    local loss = (output * weight):sum()
    loss:backward()
    same(query.grad, slice_tensor(full_q.grad, start, stop), tolerance, "long sequence ring query gradient")
    same(key.grad, slice_tensor(full_k.grad, start, stop), tolerance, "long sequence ring key gradient")
    same(value.grad, slice_tensor(full_v.grad, start, stop), tolerance, "long sequence ring value gradient")
end

local function llama_case(mode, partition)
    local config = {
        model_type = "llama", vocab_size = 24, hidden_size = 8, num_attention_heads = 2,
        num_key_value_heads = 1, head_dim = 4, intermediate_size = 16, num_hidden_layers = 2,
        max_position_embeddings = 16, context = 16, rms_norm_eps = 1e-5, rope_theta = 10000,
        tie_word_embeddings = false, dtype = "float32", seed = 17,
    }
    local normalized = llama.config_from_hf(config)
    local serial = llama.new(normalized, "cuda")
    local model = llama.new(normalized, "cuda")
    model:load_state_dict(serial:state_dict())
    local replica = group:replicate(model)
    local cp_options = { mode = mode }
    if partition then cp_options.partition = partition end
    local cp = group:context_parallel(cp_options)
    local local_time = partition == "zigzag" and 4 or 3
    local total_time = local_time * size
    local ids_values, label_values, position_values = {}, {}, {}
    for b = 1, 2 do
        for t = 1, total_time do
            local index = (b - 1) * total_time + t
            ids_values[#ids_values + 1] = ((index * 7 + 3) % config.vocab_size) + 1
            label_values[#label_values + 1] = ((index * 5 + 11) % config.vocab_size) + 1
            position_values[#position_values + 1] = t
        end
    end
    local ids = sm.indices(ids_values, { 2, total_time }, { device = "cuda", dtype = "int64" })
    local labels = sm.indices(label_values, { 2, total_time }, { device = "cuda", dtype = "int64" })
    local positions = sm.indices(position_values, { 2, total_time }, { device = "cuda", dtype = "int64" })

    serial:zero_grad()
    local serial_logits = serial(ids)
    local serial_loss = sm.nn.cross_entropy(serial_logits:reshape({ 2 * total_time, config.vocab_size }),
        labels:reshape({ 2 * total_time }))
    serial_loss:backward()

    local start, stop = rank * local_time + 1, (rank + 1) * local_time
    local selector = partition == "zigzag" and zigzag_selector(rank, size, local_time) or nil
    local local_ids = local_slice_tensor(ids, selector, start, stop, 2)
    local local_labels = local_slice_tensor(labels, selector, start, stop, 2)
    local local_positions = local_slice_tensor(positions, selector, start, stop, 2)
    local expected_logits = local_slice_tensor(serial_logits, selector, start, stop, 2)
    local tolerance = 4e-4
    local positioned = sm.no_grad(function()
        return model(local_ids, { context_parallel = cp, position_ids = local_positions })
    end)
    same(positioned, expected_logits, tolerance, mode .. " Llama explicit position_ids logits")

    model:zero_grad()
    local local_logits = model(local_ids, { context_parallel = cp })
    same(local_logits, expected_logits, tolerance, mode .. " Llama logits")
    local local_loss = sm.nn.cross_entropy(local_logits:reshape({ 2 * local_time, config.vocab_size }),
        local_labels:reshape({ 2 * local_time }))
    local_loss:backward()
    replica:sync_gradients()
    local serial_parameters = {}
    for name, parameter in serial:named_parameters() do serial_parameters[name] = parameter end
    for name, parameter in model:named_parameters() do
        local expected = assert(serial_parameters[name], "missing serial parameter " .. name)
        if expected.grad ~= nil then same(parameter.grad, expected.grad, tolerance, mode .. " Llama gradient " .. name)
        else assert(parameter.grad == nil, mode .. " unexpected Llama gradient " .. name) end
    end
    local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.01 })
    local baseline = sm.optim.AdamW(serial:parameters(), { lr = 0.01 })
    optimizer:step()
    baseline:step()
    for name, parameter in model:named_parameters() do
        same(parameter, serial_parameters[name], tolerance, mode .. " Llama update " .. name)
    end
    local mask_values = {}
    for b = 1, 2 do
        for query = 1, total_time do
            for key = 1, total_time do
                local blocked = (query > 1 and key == 1)
                    or (b == 2 and query < total_time and key == total_time)
                mask_values[#mask_values + 1] = blocked and 1 or 0
            end
        end
    end
    local user_mask = make(mask_values, { 2, 1, total_time, total_time }, "float32", false)
    serial:zero_grad()
    model:zero_grad()
    local serial_mask_logits = serial(ids, { attention_mask = user_mask })
    local serial_mask_loss = sm.nn.cross_entropy(
        serial_mask_logits:reshape({ 2 * total_time, config.vocab_size }), labels:reshape({ 2 * total_time }))
    serial_mask_loss:backward()
    local local_mask_logits = model(local_ids, { context_parallel = cp, attention_mask = user_mask })
    same(local_mask_logits, local_slice_tensor(serial_mask_logits, selector, start, stop, 2), tolerance,
        mode .. " Llama attention_mask logits")
    local local_mask_loss = sm.nn.cross_entropy(
        local_mask_logits:reshape({ 2 * local_time, config.vocab_size }), local_labels:reshape({ 2 * local_time }))
    local_mask_loss:backward()
    replica:sync_gradients()
    for name, parameter in model:named_parameters() do
        local expected = assert(serial_parameters[name], "missing serial parameter " .. name)
        if expected.grad ~= nil then
            same(parameter.grad, expected.grad, tolerance, mode .. " Llama attention_mask gradient " .. name)
        else assert(parameter.grad == nil, mode .. " unexpected Llama attention_mask gradient " .. name) end
    end
    check.fails("context parallel attention attention_mask", function()
        model(local_ids, { context_parallel = cp, attention_mask = sm.zeros({ 1, 1, 1, 1 }, { device = "cuda" }) })
    end)
    check.fails("Llama context_parallel must be a context parallel object", function()
        model(local_ids, { context_parallel = {} })
    end)
end

local function llama_documents_case(mode, partition)
    local config = {
        model_type = "llama", vocab_size = 16, hidden_size = 8, num_attention_heads = 2,
        num_key_value_heads = 1, head_dim = 4, intermediate_size = 16, num_hidden_layers = 1,
        max_position_embeddings = 16, context = 16, rms_norm_eps = 1e-5, rope_theta = 10000,
        tie_word_embeddings = false, dtype = "float32", seed = 19,
    }
    local normalized = llama.config_from_hf(config)
    local serial = llama.new(normalized, "cuda")
    local model = llama.new(normalized, "cuda")
    model:load_state_dict(serial:state_dict())
    local replica = group:replicate(model)
    local cp_options = { mode = mode }
    if partition then cp_options.partition = partition end
    local cp = group:context_parallel(cp_options)
    local local_time = partition == "zigzag" and 4 or 3
    local total_time = local_time * size
    local function values(seed)
        local result = {}
        for b = 1, 2 do
            for t = 1, total_time do
                local index = (b - 1) * total_time + t
                result[#result + 1] = ((index * 7 + seed) % config.vocab_size) + 1
            end
        end
        return result
    end
    local ids = sm.indices(values(3), { 2, total_time }, { device = "cuda", dtype = "int64" })
    local labels = sm.indices(values(11), { 2, total_time }, { device = "cuda", dtype = "int64" })
    local document_values_list = document_values(2, total_time)
    local documents = sm.indices(document_values_list, { 2, total_time }, { device = "cuda", dtype = "int64" })
    local mask = sm.data.document_mask(documents, { causal = true })
    serial:zero_grad()
    local serial_logits = serial(ids, { attention_mask = mask })
    local serial_loss = sm.nn.cross_entropy(serial_logits:reshape({ 2 * total_time, config.vocab_size }),
        labels:reshape({ 2 * total_time }))
    serial_loss:backward()
    local start, stop = rank * local_time + 1, (rank + 1) * local_time
    local selector = partition == "zigzag" and zigzag_selector(rank, size, local_time) or nil
    local local_ids = local_slice_tensor(ids, selector, start, stop, 2)
    local local_labels = local_slice_tensor(labels, selector, start, stop, 2)
    local local_documents = local_slice_tensor(documents, selector, start, stop, 2)
    model:zero_grad()
    local local_logits = model(local_ids, { context_parallel = cp, document_ids = local_documents })
    same(local_logits, local_slice_tensor(serial_logits, selector, start, stop, 2), 4e-4,
        mode .. " Llama document_ids logits")
    local local_loss = sm.nn.cross_entropy(local_logits:reshape({ 2 * local_time, config.vocab_size }),
        local_labels:reshape({ 2 * local_time }))
    local_loss:backward()
    replica:sync_gradients()
    local serial_parameters = {}
    for name, parameter in serial:named_parameters() do serial_parameters[name] = parameter end
    for name, parameter in model:named_parameters() do
        local expected = assert(serial_parameters[name], "missing serial parameter " .. name)
        if expected.grad ~= nil then
            same(parameter.grad, expected.grad, 4e-4, mode .. " Llama document_ids gradient " .. name)
        else assert(parameter.grad == nil, mode .. " unexpected Llama gradient " .. name) end
    end
    check.fails("Llama document_ids requires context_parallel", function()
        model(local_ids, { document_ids = local_documents })
    end)
    check.fails("Llama document_ids must be an int32 or int64 tensor", function()
        model(local_ids, { context_parallel = cp,
            document_ids = sm.tensor({ 1, 2, 3 }, { 1, 3 }, { device = "cuda" }) })
    end)
    check.fails("Llama document_ids must have shape [batch, time]", function()
        model(local_ids, { context_parallel = cp,
            document_ids = sm.indices({ 1, 2 }, { 2 }, { device = "cuda" }) })
    end)
end

local ok, failure = xpcall(function()
    check.fails("unknown context parallel option", function() group:context_parallel({ extra = true }) end)
    check.fails("context parallel mode must be 'ring' or 'all_gather'", function()
        group:context_parallel({ mode = "invalid" })
    end)
    attention_case("ring", "float32", true, false)
    attention_case("ring", "float32", false, false)
    attention_case("ring", "float32", true, true)
    attention_case("ring", "float32", true, false, { window_size = 2, sink_tokens = 0 })
    attention_case("ring", "float32", true, false, { window_size = 4, sink_tokens = 1 })
    attention_case("ring", "float64", true, false)
    attention_case("all_gather", "float32", true, false)
    attention_case("all_gather", "float32", true, true)
    attention_case("all_gather", "float64", true, false)
    attention_case("all_gather", "float64", false, false)
    attention_case("all_gather", "float64", true, false, { window_size = 4, sink_tokens = 1 }, true)
    attention_case("all_gather", "float32", true, false, { window_size = 2, sink_tokens = 0 })
    attention_case("all_gather", "float32", true, false, { window_size = 4, sink_tokens = 1 })
    attention_case("ring", "float32", true, false, nil, true)
    attention_case("ring", "float32", false, false, nil, true)
    attention_case("ring", "float32", true, false, { window_size = 4, sink_tokens = 1 }, true)
    attention_case("all_gather", "float32", true, false, nil, true)
    attention_case("all_gather", "float32", false, false, nil, true)
    attention_case("all_gather", "float32", true, false, { window_size = 4, sink_tokens = 1 }, true)
    attention_mask_case("ring", "float32", true)
    attention_mask_case("ring", "float64", true)
    attention_mask_case("ring", "float64", false)
    attention_mask_case("ring", "float32", true, { window_size = 4, sink_tokens = 1 })
    attention_mask_case("ring", "float32", true, nil, true)
    attention_mask_case("all_gather", "float64", true, nil, true)
    attention_mask_case("all_gather", "float32", true)
    attention_mask_case("all_gather", "float64", true)
    attention_mask_case("all_gather", "float32", true, { window_size = 4, sink_tokens = 1 })
    attention_bias_case("ring", "float32", true, true)
    attention_bias_case("all_gather", "float32", false, false)
    attention_bias_case("all_gather", "float64", true, true)
    attention_bias_case("ring", "float64", true, false)
    attention_dropout_case("ring", "float32", true)
    attention_dropout_case("ring", "float64", false)
    attention_dropout_case("all_gather", "float32", true)
    attention_dropout_case("all_gather", "float64", false)
    attention_case("ring", "float32", true, false, nil, false, "zigzag")
    attention_case("ring", "float64", true, false, nil, false, "zigzag")
    attention_case("ring", "float32", false, true, nil, false, "zigzag")
    attention_case("ring", "float32", true, false, { window_size = 4, sink_tokens = 1 }, true, "zigzag")
    attention_mask_case("ring", "float32", true, nil, true, "zigzag")
    attention_mask_case("ring", "float64", false, nil, false, "zigzag")
    attention_bias_case("ring", "float32", true, true, "zigzag")
    attention_bias_case("ring", "float64", false, false, "zigzag")
    attention_dropout_case("ring", "float32", true, "zigzag")
    attention_case("all_gather", "float32", true, false, nil, false, "zigzag")
    attention_case("all_gather", "float64", false, true, nil, false, "zigzag")
    attention_case("all_gather", "float32", true, false, { window_size = 4, sink_tokens = 1 }, true, "zigzag")
    attention_mask_case("all_gather", "float32", true, nil, true, "zigzag")
    attention_bias_case("all_gather", "float64", false, false, "zigzag")
    attention_dropout_case("all_gather", "float32", true, "zigzag")
    local cp = group:context_parallel({ mode = "ring" })
    assert(cp:partition() == "contiguous")
    local zigzag_cp = group:context_parallel({ mode = "ring", partition = "zigzag" })
    assert(zigzag_cp:partition() == "zigzag")
    check.fails("context parallel partition must be 'contiguous' or 'zigzag'", function()
        group:context_parallel({ partition = "invalid" })
    end)
    local probe = make({ 1, 2, 3, 4 }, { 1, 1, 1, 4 }, "float32", false)
    check.fails("unknown context parallel attention option", function()
        cp:attention(probe, probe, probe, { extra = 1 })
    end)
    check.fails("context parallel attention causal must be a boolean", function()
        cp:attention(probe, probe, probe, { causal = 1 })
    end)
    check.fails("context parallel attention window_size must be a positive exact integer", function()
        cp:attention(probe, probe, probe, { window_size = 0 })
    end)
    check.fails("attention sliding window requires causal=true", function()
        cp:attention(probe, probe, probe, { causal = false, window_size = 2 })
    end)
    check.fails("attention sink_tokens requires window_size", function()
        cp:attention(probe, probe, probe, { sink_tokens = 1 })
    end)
    check.fails("context parallel attention dropout must be in [0, 1)", function()
        cp:attention(probe, probe, probe, { dropout = 1 })
    end)
    check.fails("context parallel attention seed must be an unsigned 32-bit integer", function()
        cp:attention(probe, probe, probe, { dropout = 0.2 })
    end)
    check.fails("context parallel attention seed must be an unsigned 32-bit integer", function()
        cp:attention(probe, probe, probe, { dropout = 0.2, seed = -1 })
    end)
    check.fails("context parallel document_ids must be an int32 or int64 CUDA tensor", function()
        cp:attention(probe, probe, probe, { document_ids = sm.indices({ 1 }, { 1 }) })
    end)
    check.fails("context parallel document_ids must match query batch and local time", function()
        cp:attention(probe, probe, probe, { document_ids = sm.indices({ 1, 2 }, { 1, 2 }, { device = "cuda" }) })
    end)
    check.fails("context parallel document_ids must contain non-negative exact integers", function()
        cp:attention(probe, probe, probe, { document_ids = sm.indices({ -1 }, { 1, 1 }, { device = "cuda" }) })
    end)
    local wrong = make({ 1, 2, 3, 4, 5, 6, 7, 8 }, { 1, 1, 2, 4 }, "float32", false)
    check.fails("incompatible query, key and value shapes", function()
        cp:attention(probe, wrong, wrong)
    end)
    local odd_probe = make({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }, { 1, 1, 3, 4 }, "float32", false)
    check.fails("even local time dimension", function()
        zigzag_cp:attention(odd_probe, odd_probe, odd_probe)
    end)
    do
        local q = make(fill_attention(1, 2, 2, 4, 11), { 1, 2, 2, 4 }, "float32", false)
        local valid_options = rank == 0 and { causal = 1 } or { causal = true }
        local failed, problem = pcall(function() cp:attention(q, q, q, valid_options) end)
        assert(not failed, "rank-local context-parallel validation error must be propagated to all ranks")
        local message = tostring(problem)
        assert(message:find(rank == 0 and "context parallel attention causal must be a boolean"
            or "another rank has invalid context parallel attention arguments", 1, true), message)
        local mismatch = "context parallel ranks disagree on mode, tensor shapes, dtypes or document IDs layout"
        if size > 1 then
            local documents = rank == 0 and sm.indices({ 1, 1 }, { 1, 2 }, { device = "cuda" }) or nil
            check.fails(mismatch, function() cp:attention(q, q, q, { document_ids = documents }) end)
            local different = rank == 0 and wrong or probe
            check.fails(mismatch, function() cp:attention(different, different, different) end)
            local different_mode = group:context_parallel({ mode = rank == 0 and "ring" or "all_gather" })
            check.fails(mismatch, function() different_mode:attention(q, q, q) end)
            local even_q = make(fill_attention(1, 2, 2, 4, 12), { 1, 2, 2, 4 }, "float32", false)
            local different_partition = group:context_parallel({
                mode = "ring", partition = rank == 0 and "zigzag" or "contiguous",
            })
            check.fails(mismatch, function() different_partition:attention(even_q, even_q, even_q) end)
        end
    end
    long_sequence_case()
    llama_case("ring")
    llama_case("all_gather")
    llama_documents_case("ring")
    llama_documents_case("all_gather")
    llama_case("ring", "zigzag")
    llama_documents_case("ring", "zigzag")
    llama_case("all_gather", "zigzag")
end, debug.traceback)
if not ok then
    group:abort()
    error(failure, 0)
end
group:close()
check.fails("closed", function() group:context_parallel({}) end)
print(("PASS NCCL context parallel rank %d/%d: ring, all_gather, GQA, documents, gradients and Llama training"):format(
    rank, size))
