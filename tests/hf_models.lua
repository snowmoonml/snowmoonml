-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local nn = sm.nn
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }
local generator = sm.random.generator(2027)

local function assert_finite(value, label)
    assert(value == value and math.abs(value) < math.huge, label .. " is non-finite")
end

local function train(model, loss_fn, steps, rate)
    local optimizer = sm.optim.AdamW(model:parameters(), { lr = rate, weight_decay = 0.01 })
    local initial, final
    for step = 1, steps do
        optimizer:zero_grad()
        local loss = loss_fn()
        assert_finite(loss:get(), "loss")
        if step == 1 then initial = loss:get() end
        loss:backward()
        for _, parameter in ipairs(model:parameters()) do
            if parameter.grad then
                assert(parameter.grad:isfinite():all():get(), "non-finite gradient")
            end
        end
        optimizer:step()
    end
    final = sm.no_grad(function()
        local value = loss_fn():get()
        assert_finite(value, "final loss")
        return value
    end)
    return initial, final
end

-- HuggingFace-style BERT masked-language-model block -----------------------
local function bert_mlm()
    local vocabulary, width, max_positions, type_vocab = 20, 8, 6, 2
    local mask_token = vocabulary
    local word = nn.Embedding(vocabulary, width, { seed = 31, device = device, padding_index = 0 })
    local positions = nn.Embedding(max_positions, width, { seed = 32, device = device })
    local token_types = nn.Embedding(type_vocab, width, { seed = 33, device = device })
    local layers = nn.ModuleList()
    for layer_index = 1, 2 do
        local layer = nn.Module(function(self, hidden, attention_mask)
            local attended = self.attention(self.norm1(hidden), { attention_mask = attention_mask })
            hidden = hidden + self.drop1(attended)
            local feed = self.fc2(nn.gelu(self.fc1(self.norm2(hidden))))
            return hidden + self.drop2(feed)
        end)
        layer:register_module("norm1", nn.LayerNorm(width, nil, device))
        layer:register_module("attention", nn.Attention(width, {
            heads = 2, context = max_positions, seed = 40 + layer_index, device = device, causal = false,
        }))
        layer:register_module("drop1", nn.Dropout(0.05, { seed = 50 + layer_index }))
        layer:register_module("norm2", nn.LayerNorm(width, nil, device))
        layer:register_module("fc1", nn.Linear(width, 4 * width, { seed = 60 + layer_index, device = device }))
        layer:register_module("fc2", nn.Linear(4 * width, width, { seed = 70 + layer_index, device = device }))
        layer:register_module("drop2", nn.Dropout(0.05, { seed = 80 + layer_index }))
        layers:register_module(tostring(layer_index), layer)
        rawset(layers, layer_index, layer)
    end
    local model = nn.Module(function(self, ids, types, mask)
        local batch, time = unpack(ids:shape())
        local pos = self.position_ids:slice(2, 1, time):expand({ batch, time })
        local hidden = self.word(ids) + self.pos(pos) + self.types(types)
        hidden = self.emb_drop(self.emb_norm(hidden))
        for i = 1, #self.layers do
            hidden = self.layers[i](hidden, mask)
        end
        hidden = self.final_norm(hidden)
        return self.head(hidden)
    end)
    model:register_module("word", word)
    model:register_module("pos", positions)
    model:register_module("types", token_types)
    model:register_module("emb_norm", nn.LayerNorm(width, nil, device))
    model:register_module("emb_drop", nn.Dropout(0.05, { seed = 90 }))
    model:register_module("layers", layers)
    model:register_module("final_norm", nn.LayerNorm(width, nil, device))
    model:register_module("head", nn.Linear(width, vocabulary, { weight = word.weight, device = device }))
    local position_ids = sm.arange(1, max_positions + 1, { device = device, dtype = "int32" }):reshape({ 1, max_positions })
    model:register_buffer("position_ids", position_ids, { persistent = false })

    local batch, time = 4, 6
    local tokens, types, labels = {}, {}, {}
    for sample = 1, batch do
        for step = 1, time do
            local token = ((sample * 5 + step * 3) % (vocabulary - 1)) + 1
            local masked = step == 2 or step == 5
            tokens[#tokens + 1] = masked and mask_token or token
            types[#types + 1] = (sample + step) % 2 + 1
            labels[#labels + 1] = masked and token or 0
        end
    end
    local ids = sm.indices(tokens, { batch, time }, { device = device })
    local type_ids = sm.indices(types, { batch, time }, { device = device })
    local target = sm.indices(labels, { batch, time }, { device = device })
    local attention_mask = sm.zeros({ batch, time, time }, options) -- nonzero entries block, unlike HF 1=keep masks

    local initial, final = train(model, function()
        local logits = model(ids, type_ids, attention_mask)
        return nn.cross_entropy(logits:reshape({ batch * time, vocabulary }), target:reshape({ batch * time }),
            { ignore_index = 0 })
    end, 160, 0.02)
    assert(final < 0.05 and final < initial * 0.1, ("BERT MLM did not converge: %f -> %f"):format(initial, final))
    model:eval()
    local sequence = model(ids, type_ids, attention_mask)
    assert(sequence:shape()[1] == batch and sequence:shape()[2] == time and sequence:shape()[3] == vocabulary)
    print(("PASS HuggingFace-style BERT MLM pattern (tied embeddings, bidirectional attention, ignore_index): %.6f -> %.6f")
        :format(initial, final))
end

-- HuggingFace-style Llama decoder with GQA, RoPE, SwiGLU, cache -----------
local function mini_llama()
    local vocabulary, width, heads, kv_heads, head_dim = 16, 16, 4, 2, 4
    local intermediate, context, depth = 32, 8, 2
    local epsilon = 1e-5
    local embed = nn.Embedding(vocabulary, width, { seed = 101, device = device })
    local layers = nn.ModuleList()
    for index = 1, depth do
        local layer = nn.Module(function(self, hidden, rotary, cache)
            local batch, time = unpack(hidden:shape())
            local norm = self.input_norm(hidden)
            local query = self.q_proj(norm):reshape({ batch, time, heads, head_dim }):transpose(2, 3)
            local key = self.k_proj(norm):reshape({ batch, time, kv_heads, head_dim }):transpose(2, 3)
            local value = self.v_proj(norm):reshape({ batch, time, kv_heads, head_dim }):transpose(2, 3)
            query = nn.rope(query, rotary)
            key = nn.rope(key, rotary)
            local attended = nn.scaled_dot_product_attention(query, key, value, { causal = true, cache = cache })
            attended = attended:transpose(2, 3):contiguous():reshape({ batch, time, width })
            hidden = hidden + self.o_proj(attended)
            local post = self.post_norm(hidden)
            local gate = nn.silu(self.gate_proj(post))
            hidden = hidden + self.down_proj(gate * self.up_proj(post))
            return hidden
        end)
        layer:register_module("input_norm", nn.RMSNorm(width, { epsilon = epsilon, device = device }))
        layer:register_module("q_proj", nn.Linear(width, heads * head_dim, { seed = 110 + index, device = device, bias = false }))
        layer:register_module("k_proj", nn.Linear(width, kv_heads * head_dim, { seed = 120 + index, device = device, bias = false }))
        layer:register_module("v_proj", nn.Linear(width, kv_heads * head_dim, { seed = 130 + index, device = device, bias = false }))
        layer:register_module("o_proj", nn.Linear(width, width, { seed = 140 + index, device = device, bias = false }))
        layer:register_module("post_norm", nn.RMSNorm(width, { epsilon = epsilon, device = device }))
        layer:register_module("gate_proj", nn.Linear(width, intermediate, { seed = 150 + index, device = device, bias = false }))
        layer:register_module("up_proj", nn.Linear(width, intermediate, { seed = 160 + index, device = device, bias = false }))
        layer:register_module("down_proj", nn.Linear(intermediate, width, { seed = 170 + index, device = device, bias = false }))
        layers:register_module(tostring(index), layer)
        rawset(layers, index, layer)
    end
    local model = nn.Module(function(self, ids, caches)
        local batch, time = unpack(ids:shape())
        local offset = caches and caches[1]:length() or 0
        assert(offset + time <= context, "Llama input exceeds context")
        local rotary = { tables = self.rotary:slice(1, offset + 1, offset + time) }
        local hidden = self.embed(ids)
        for i = 1, #self.layers do
            hidden = self.layers[i](hidden, rotary, caches and caches[i])
        end
        hidden = self.norm(hidden)
        return self.head(hidden)
    end)
    model:register_module("embed", embed)
    model:register_module("layers", layers)
    model:register_module("norm", nn.RMSNorm(width, { epsilon = epsilon, device = device }))
    model:register_module("head", nn.Linear(width, vocabulary, { weight = embed.weight, device = device, bias = false }))
    local rotary = nn.rope_tables(context, { dims = head_dim, base = 10000, device = device })
    model:register_buffer("rotary", rotary, { persistent = false })
    model:register_buffer("position_ids", sm.arange(1, context + 1, { device = device, dtype = "int32" }), { persistent = false })

    local batch, time = 4, 6
    local input_tokens, target_tokens = {}, {}
    for sample = 1, batch do
        for step = 1, time do
            input_tokens[#input_tokens + 1] = ((sample * 2 + step) % vocabulary) + 1
            target_tokens[#target_tokens + 1] = ((sample * 2 + step + 1) % vocabulary) + 1
        end
    end
    local X = sm.indices(input_tokens, { batch, time }, { device = device })
    local Y = sm.indices(target_tokens, { batch, time }, { device = device })
    local initial, final = train(model, function()
        return nn.cross_entropy(model(X):reshape({ batch * time, vocabulary }), Y:reshape({ batch * time }))
    end, 120, 0.05)
    assert(final < 0.05 and final < initial * 0.1, ("Llama LM did not converge: %f -> %f"):format(initial, final))

    model:eval()
    local full_logits = sm.no_grad(function() return model(X) end)
    local caches = {}
    for index = 1, depth do
        caches[index] = nn.KVCache({ batch = batch, heads = kv_heads, key_depth = head_dim,
            capacity = context, device = device })
    end
    sm.no_grad(function()
        local first = model(X:slice(2, 1, 3), caches)
        local second = model(X:slice(2, 4, time), caches)
        local combined = sm.concat({ first, second }, 2)
        assert((combined - full_logits):abs():max():get() < 2e-5, "cached Llama logits differ from full forward")
        local next_token = sm.indices({ 1, 2, 3, 4 }, { batch, 1 }, { device = device })
        local logits = model(next_token, caches)
        assert(logits:shape()[1] == batch and logits:shape()[3] == vocabulary)
        local sampled = sm.sample_token(logits:slice(2, 1, 1):reshape({ batch, vocabulary }))
        assert(sampled:shape()[1] == batch and sampled:min():get() >= 1 and sampled:max():get() <= vocabulary)
    end)
    -- Tied embedding weight appears once and receives gradients through both paths.
    local parameters, seen = model:parameters(), {}
    local count = 0
    for _, parameter in ipairs(parameters) do
        if not seen[parameter] then
            seen[parameter] = true
            count = count + 1
        end
    end
    assert(#parameters == count, "tied parameters must be deduplicated")
    local state = model:state_dict()
    assert(state["embed.weight"] ~= nil and state["head.weight"] == nil, "tied state must use the first name")
    model:zero_grad()
    for _, parameter in ipairs(parameters) do assert(parameter.grad == nil) end
    print(("PASS HuggingFace-style Llama GQA/RoPE/SwiGLU/KV cache and causal LM loss: %.6f -> %.6f")
        :format(initial, final))
end

-- HuggingFace-style encoder-decoder with cross attention ----------------
local function seq2seq()
    local vocabulary, width, heads, head_dim = 10, 8, 2, 4
    local source_length, target_length, context, batch = 4, 4, 5, 4
    local embedding = nn.Embedding(vocabulary, width, { seed = 201, device = device })
    local encoder = nn.Module(function(self, ids)
        local time = ids:shape()[2]
        local pos = self.position_ids:slice(2, 1, time):expand({ ids:shape()[1], time })
        local hidden = embedding(ids) + self.positions(pos)
        hidden = self.norm1(hidden)
        hidden = hidden + self.drop(self.self_attn(hidden))
        hidden = hidden + self.fc2(nn.gelu(self.fc1(self.norm2(hidden))))
        return hidden
    end)
    encoder:register_module("positions", nn.Embedding(context, width, { seed = 202, device = device }))
    encoder:register_buffer("position_ids",
        sm.arange(1, context + 1, { device = device, dtype = "int32" }):reshape({ 1, context }), { persistent = false })
    encoder:register_module("norm1", nn.LayerNorm(width, nil, device))
    encoder:register_module("norm2", nn.LayerNorm(width, nil, device))
    encoder:register_module("self_attn", nn.Attention(width, {
        heads = heads, context = context, seed = 203, device = device, causal = false,
    }))
    encoder:register_module("fc1", nn.Linear(width, 16, { seed = 204, device = device }))
    encoder:register_module("fc2", nn.Linear(16, width, { seed = 205, device = device }))
    encoder:register_module("drop", nn.Dropout(0.05, { seed = 206 }))
    local decoder = nn.Module(function(self, ids, memory)
        local batch_size, time = unpack(ids:shape())
        local pos = self.position_ids:slice(2, 1, time):expand({ batch_size, time })
        local hidden = embedding(ids) + self.positions(pos)
        local normalized = self.norm1(hidden)
        hidden = hidden + self.self_attn(normalized)
        normalized = self.norm2(hidden)
        local query = self.query_proj(normalized):reshape({ batch_size, time, heads, head_dim }):transpose(2, 3)
        local keys = self.key_proj(memory):reshape({ batch_size, source_length, heads, head_dim }):transpose(2, 3)
        local values = self.value_proj(memory):reshape({ batch_size, source_length, heads, head_dim }):transpose(2, 3)
        local cross = nn.scaled_dot_product_attention(query, keys, values, { causal = false })
        cross = cross:transpose(2, 3):contiguous():reshape({ batch_size, time, width })
        hidden = hidden + self.output_proj(cross)
        hidden = hidden + self.fc2(nn.gelu(self.fc1(self.norm3(hidden))))
        return self.head(self.norm4(hidden))
    end)
    decoder:register_module("positions", nn.Embedding(context, width, { seed = 207, device = device }))
    decoder:register_buffer("position_ids",
        sm.arange(1, context + 1, { device = device, dtype = "int32" }):reshape({ 1, context }), { persistent = false })
    decoder:register_module("norm1", nn.LayerNorm(width, nil, device))
    decoder:register_module("self_attn", nn.Attention(width, {
        heads = heads, context = context, seed = 208, device = device,
    }))
    decoder:register_module("norm2", nn.LayerNorm(width, nil, device))
    decoder:register_module("query_proj", nn.Linear(width, width, { seed = 209, device = device }))
    decoder:register_module("key_proj", nn.Linear(width, width, { seed = 210, device = device }))
    decoder:register_module("value_proj", nn.Linear(width, width, { seed = 211, device = device }))
    decoder:register_module("output_proj", nn.Linear(width, width, { seed = 212, device = device }))
    decoder:register_module("norm3", nn.LayerNorm(width, nil, device))
    decoder:register_module("fc1", nn.Linear(width, 16, { seed = 213, device = device }))
    decoder:register_module("fc2", nn.Linear(16, width, { seed = 214, device = device }))
    decoder:register_module("norm4", nn.LayerNorm(width, nil, device))
    decoder:register_module("head", nn.Linear(width, vocabulary, { weight = embedding.weight, device = device }))
    local model = nn.Module(function(self, source, decoder_input)
        local memory = self.encoder(source)
        return self.decoder(decoder_input, memory), memory
    end)
    model:register_module("encoder", encoder)
    model:register_module("decoder", decoder)

    local bos = vocabulary
    local source_data, target_data, decoder_data = {}, {}, {}
    for sample = 1, batch do
        local target = {}
        for step = 1, source_length do
            local token = ((sample * 3 + step * 2) % (vocabulary - 1)) + 1
            source_data[#source_data + 1] = token
            target[step] = token
        end
        local reversed = {}
        for step = 1, target_length do
            reversed[step] = target[target_length - step + 1]
        end
        for step = 1, target_length do
            target_data[#target_data + 1] = reversed[step]
            decoder_data[#decoder_data + 1] = step == 1 and bos or reversed[step - 1]
        end
    end
    -- Decoder input is BOS followed by the preceding target token.
    local S = sm.indices(source_data, { batch, source_length }, { device = device })
    local Y = sm.indices(target_data, { batch, target_length }, { device = device })
    local D = sm.indices(decoder_data, { batch, target_length }, { device = device })
    local initial, final = train(model, function()
        local logits = model(S, D)
        return nn.cross_entropy(logits:reshape({ batch * target_length, vocabulary }),
            Y:reshape({ batch * target_length }))
    end, 120, 0.03)
    assert(final < 0.05, ("sequence-to-sequence did not converge: %f -> %f"):format(initial, final))
    model:eval()
    sm.no_grad(function()
        local memory = model.encoder(S)
        local generated = {}
        local input = sm.indices({ bos, bos, bos, bos }, { batch, 1 }, { device = device })
        for step = 1, target_length do
            local logits = model.decoder(input, memory):slice(2, step, step):contiguous():reshape({ batch, vocabulary })
            local token = logits:argmax(2, false)
            generated[step] = token
            if step < target_length then
                input = sm.concat({ input, token:reshape({ batch, 1 }) }, 2)
            end
        end
        local output = sm.stack(generated, 2)
        check.tensor(output, { batch, target_length }, Y:to_table({ flat = true }))
    end)
    print(("PASS HuggingFace-style T5-style encoder/decoder with cross attention: %.6f -> %.6f")
        :format(initial, final))
end

bert_mlm()
mini_llama()
seq2seq()
print("PASS " .. device .. " HuggingFace-style BERT, Llama, and encoder-decoder conformance")
