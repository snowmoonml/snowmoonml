-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local nn = sm.nn
local check = require("tests.check")

local device = arg[1] or "cpu"
local options = { device = device }

local function close(actual, expected, label, tolerance)
    local diff = (actual - expected):abs():max():get()
    assert(diff <= (tolerance or 2e-6), label .. " differs: " .. tostring(diff))
end

local function random(shape, seed)
    return sm.randn(shape, sm.random.generator(seed), options)
end

local function block_mask(time, causal)
    local values = {}
    for query = 1, time do
        for key = 1, time do
            values[#values + 1] = (causal and key > query) and 1 or 0
        end
    end
    return sm.tensor(values, { time, time }, options)
end

local function manual_encoder_token(layer, x)
    local attended
    local hidden
    if layer.norm_first then
        local normalized = layer.norm1(x)
        attended = layer.self_attn.out_proj(layer.self_attn.v_proj(normalized))
        hidden = x + attended
        local feed = layer.linear2(layer.activation(layer.linear1(layer.norm2(hidden))))
        return hidden + feed
    else
        attended = layer.self_attn.out_proj(layer.self_attn.v_proj(x))
        hidden = layer.norm1(x + attended)
        local feed = layer.linear2(layer.activation(layer.linear1(hidden)))
        return layer.norm2(hidden + feed)
    end
end

for _, norm_first in ipairs({ false, true }) do
    local layer = nn.TransformerEncoderLayer(4, 2, {
        device = device, seed = 11, dropout = 0, activation = "silu",
        dim_feedforward = 6, norm_first = norm_first,
    })
    local x = random({ 1, 1, 4 }, 21)
    local actual = layer(x)
    local expected = manual_encoder_token(layer, x)
    close(actual, expected, "encoder token formula norm_first=" .. tostring(norm_first))
    assert(actual:shape()[1] == 1 and actual:shape()[2] == 1 and actual:shape()[3] == 4)
end

local encoder = nn.TransformerEncoderLayer(4, 2, { device = device, seed = 31, dropout = 0 })
assert(encoder.causal == false and encoder.norm_first == false)
local input = random({ 2, 3, 4 }, 32):requires_grad_()
local encoded = encoder(input)
check.gradient(function(value) return encoder(value) end, { input:detach() })
local output_weights = random({ 2, 3, 4 }, 33)
local encoded_loss = (encoded * output_weights):sum()
encoded_loss:backward()
for _, parameter in ipairs(encoder:parameters()) do
    assert(parameter.grad ~= nil and parameter.grad:isfinite():all():get(), "encoder parameter gradient missing")
end
assert(input.grad ~= nil and input.grad:isfinite():all():get())

local function manual_decoder_token(layer, target, memory)
    local attended, cross, hidden
    if layer.norm_first then
        local normalized = layer.norm1(target)
        attended = layer.self_attn.out_proj(layer.self_attn.v_proj(normalized))
        hidden = target + attended
        normalized = layer.norm2(hidden)
        cross = layer.cross_attn.out_proj(layer.cross_attn.v_proj(memory))
        hidden = hidden + cross
        local feed = layer.linear2(layer.activation(layer.linear1(layer.norm3(hidden))))
        return hidden + feed
    else
        attended = layer.self_attn.out_proj(layer.self_attn.v_proj(target))
        hidden = layer.norm1(target + attended)
        cross = layer.cross_attn.out_proj(layer.cross_attn.v_proj(memory))
        hidden = layer.norm2(hidden + cross)
        local feed = layer.linear2(layer.activation(layer.linear1(hidden)))
        return layer.norm3(hidden + feed)
    end
end

for _, norm_first in ipairs({ false, true }) do
    local layer = nn.TransformerDecoderLayer(4, 2, {
        device = device, seed = 12, dropout = 0, activation = "gelu",
        dim_feedforward = 6, norm_first = norm_first,
    })
    local target_token = random({ 1, 1, 4 }, 22)
    local memory_token = random({ 1, 1, 4 }, 23)
    close(layer(target_token, memory_token), manual_decoder_token(layer, target_token, memory_token),
        "decoder token formula norm_first=" .. tostring(norm_first))
end
local no_bias = nn.TransformerEncoderLayer(4, 2, { device = device, seed = 13, dropout = 0, bias = false })
assert(no_bias.self_attn.q_proj.bias == nil and no_bias.linear1.bias == nil)
assert(no_bias(random({ 1, 2, 4 }, 24)):shape()[3] == 4)

-- Causal option and an explicit causal block mask are equivalent, including sliced masks.
local causal_layer = nn.TransformerEncoderLayer(4, 2, { device = device, seed = 41, dropout = 0, causal = true })
local masked_layer = nn.TransformerEncoderLayer(4, 2, { device = device, seed = 99, dropout = 0 })
masked_layer:load_state_dict(causal_layer:state_dict())
local mask4 = block_mask(4, true)
local causal_input = random({ 1, 4, 4 }, 42)
local causal_output = causal_layer(causal_input)
close(masked_layer(causal_input, { mask = mask4 }), causal_output, "causal encoder mask equivalence")
close(masked_layer(causal_input, mask4), causal_output, "positional causal mask")
close(causal_layer(causal_input:slice(2, 1, 2)), causal_output:slice(2, 1, 2), "causal prefix")
local noncontiguous = mask4:transpose(1, 2):contiguous():transpose(1, 2)
assert(not require("snowmoon.core.layout").is_contiguous(require("snowmoon.core.tensor").state(noncontiguous)))
close(masked_layer(causal_input, { mask = noncontiguous }), causal_output, "non-contiguous mask")

-- Padding and pairwise masks block keys without changing the valid outputs.
local padded = sm.concat({ random({ 1, 2, 4 }, 51), random({ 1, 2, 4 }, 52) * 10 + 7 }, 2)
local padding = sm.tensor({ 0, 0, 1, 1 }, { 1, 4 }, options)
local reference = encoder(random({ 1, 2, 4 }, 51))
local padded_output = encoder(padded, { padding_mask = padding })
close(padded_output:slice(2, 1, 2), reference, "padding mask valid positions")
local bool_padding = sm.tensor({ false, false, true, true }, { 1, 4 }, { device = device, dtype = "bool" })
close(encoder(padded, { padding_mask = bool_padding }), padded_output, "bool padding mask")

local pair = sm.zeros({ 4, 4 }, options)
pair:set_(1, 1, 2) -- block (query1, key2)
pair:set_(1, 3, 1) -- block (query3, key1)
local pair_reference = random({ 1, 4, 4 }, 53)
local pair_modified = pair_reference:clone()
sm.no_grad(function()
    for feature = 1, 4 do
        pair_modified:set_(pair_modified:get(1, 2, feature) + 100, 1, 2, feature)
    end
end)
local pair_out = encoder(pair_reference, { mask = pair })
local pair_changed = encoder(pair_modified, { mask = pair })
close(pair_out:select(2, 1), pair_changed:select(2, 1), "pairwise blocked key (1, 2)")
assert((pair_out:select(2, 3) - pair_changed:select(2, 3)):abs():max():get() > 1e-4)
local pair_first_modified = pair_reference:clone()
sm.no_grad(function()
    for feature = 1, 4 do
        pair_first_modified:set_(pair_first_modified:get(1, 1, feature) - 100, 1, 1, feature)
    end
end)
local pair_first_changed = encoder(pair_first_modified, { mask = pair })
close(pair_out:select(2, 3), pair_first_changed:select(2, 3), "pairwise blocked key (3, 1)")
assert((pair_out:select(2, 2) - pair_first_changed:select(2, 2)):abs():max():get() > 1e-4)
local batched_mask = sm.stack({ pair, sm.zeros({ 4, 4 }, options) }, 1)
local batched_out = encoder(sm.concat({ pair_reference, pair_reference:clone() }, 1), { mask = batched_mask })
close(batched_out:select(1, 1), pair_out:select(1, 1), "batched pairwise mask")
assert((batched_out:select(1, 2) - pair_out:select(1, 1)):abs():max():get() > 1e-5)
local bool_values = {}
for row = 1, 4 do
    for column = 1, 4 do bool_values[#bool_values + 1] = pair:get(row, column) ~= 0 end
end
local bool_pair = sm.tensor(bool_values, { 4, 4 }, { device = device, dtype = "bool" })
close(encoder(pair_reference, { mask = bool_pair }), pair_out, "bool pairwise mask")
check.fails("cannot combine a table with positional masks", function() encoder(input, { mask = pair }, padding) end)
check.fails("unknown TransformerEncoder forward option", function() encoder(input, { src_key_padding = padding }) end)
check.fails("was specified more than once", function() encoder(input, { mask = pair, src_mask = pair }) end)
check.fails("must be a float32 or bool tensor", function()
    encoder(input, { mask = sm.zeros({ 3, 3 }, { device = device, dtype = "int64" }) })
end)
check.fails("shape must be", function() encoder(input, { mask = sm.zeros({ 2, 3 }, options) }) end)
check.fails("padding_mask must have shape", function() encoder(input, { padding_mask = sm.zeros({ 2, 2 }, options) }) end)

-- Decoder causal self-attention, cross-attention, memory masks, and option aliases.
local decoder = nn.TransformerDecoderLayer(4, 2, { device = device, seed = 61, dropout = 0, activation = "gelu" })
assert(decoder.causal == true)
local memory = random({ 2, 5, 4 }, 62):requires_grad_()
local target = random({ 2, 4, 4 }, 63):requires_grad_()
local decoded = decoder(target, memory)
check.gradient(function(t, m) return decoder(t, m) end, { target:detach(), memory:detach() })
local future_changed = sm.concat({ target:detach():slice(2, 1, 2), target:detach():slice(2, 3, 4) * 3 + 1 }, 2)
local future_output = decoder(future_changed, memory:detach())
close(decoded:slice(2, 1, 2), future_output:slice(2, 1, 2), "decoder causal prefix")
assert((decoded:slice(2, 3, 4) - future_output:slice(2, 3, 4)):abs():max():get() > 1e-4)
local prefix_decoded = decoder(target:slice(2, 1, 2), memory)
close(prefix_decoded, decoded:slice(2, 1, 2), "decoder prefix forward")

local noncausal = nn.TransformerDecoderLayer(4, 2, { device = device, seed = 61, dropout = 0,
    activation = "gelu", causal = false })
noncausal:load_state_dict(decoder:state_dict())
local noncausal_future = noncausal(future_changed, memory:detach())
assert((noncausal_future:slice(2, 1, 2) - noncausal(target:detach(), memory:detach()):slice(2, 1, 2))
    :abs():max():get() > 1e-4, "causal=false decoder must read future tokens")

local memory_padding = sm.tensor({ 0, 0, 1, 0, 1, 0, 1, 1, 0, 0 }, { 2, 5 }, options)
local memory_modified = memory:detach():clone()
sm.no_grad(function()
    for row = 1, 2 do
        for column = 1, 5 do
            if memory_padding:get(row, column) ~= 0 then
                for feature = 1, 4 do
                    memory_modified:set_(memory_modified:get(row, column, feature) + 50, row, column, feature)
                end
            end
        end
    end
end)
local cross_out = decoder(target:detach(), memory:detach(), { memory_padding_mask = memory_padding })
local cross_changed = decoder(target:detach(), memory_modified, { memory_key_padding_mask = memory_padding })
close(cross_out, cross_changed, "decoder memory padding mask")

local self_mask_values, memory_mask_values = {}, {}
for query = 1, 4 do
    for key = 1, 4 do self_mask_values[#self_mask_values + 1] = (query == 1 and key == 2) and 1 or 0 end
    for key = 1, 5 do memory_mask_values[#memory_mask_values + 1] = (query == 1 and key >= 2) and 1 or 0 end
end
local self_mask = sm.tensor(self_mask_values, { 4, 4 }, options)
local memory_mask = sm.tensor(memory_mask_values, { 4, 5 }, options)
local target_modified = target:detach():clone()
sm.no_grad(function()
    for batch = 1, 2 do
        for feature = 1, 4 do
            target_modified:set_(target_modified:get(batch, 2, feature) + 99, batch, 2, feature)
        end
    end
end)
local self_masked = noncausal(target:detach(), memory:detach(), { self_mask = self_mask })
local self_masked_changed = noncausal(target_modified, memory:detach(), { self_mask = self_mask })
close(self_masked:select(2, 1), self_masked_changed:select(2, 1), "decoder self mask")
assert((self_masked:select(2, 3) - self_masked_changed:select(2, 3)):abs():max():get() > 1e-4,
    "unblocked decoder query should read the changed key")

local memory_for_mask = memory:detach():clone()
sm.no_grad(function()
    for column = 2, 5 do
        for feature = 1, 4 do memory_for_mask:set_(memory_for_mask:get(1, column, feature) + 80, 1, column, feature) end
    end
end)
local masked_memory = decoder(target:detach():slice(1, 1, 1), memory:detach():slice(1, 1, 1), {
    memory_mask = memory_mask,
})
local masked_memory_changed = decoder(target:detach():slice(1, 1, 1), memory_for_mask:slice(1, 1, 1), {
    memory_mask = memory_mask,
})
close(masked_memory:select(2, 1), masked_memory_changed:select(2, 1), "decoder memory pairwise mask")
assert((masked_memory:select(2, 2) - masked_memory_changed:select(2, 2)):abs():max():get() > 1e-4,
    "unblocked decoder query should read changed memory")
local positional_decoded = decoder(target:detach(), memory:detach(),
    self_mask, memory_mask, sm.zeros({ 2, 4 }, options), sm.zeros({ 2, 5 }, options))
local option_decoded = decoder(target:detach(), memory:detach(), {
    tgt_mask = self_mask, memory_mask = memory_mask,
    tgt_key_padding_mask = sm.zeros({ 2, 4 }, options),
    memory_key_padding_mask = sm.zeros({ 2, 5 }, options),
})
close(positional_decoded, option_decoded, "decoder positional vs option masks")

-- Containers clone their template layer, search aliases, preserve state, and support optional norms.
local template = nn.TransformerEncoderLayer(4, 2, { device = device, seed = 71, dropout = 0 })
local stack = nn.TransformerEncoder(template, 2)
assert(#stack.layers == 2 and #stack:parameters() == 2 * #template:parameters())
local layers = stack.layers
local manual_one = layers[1](input:detach())
local manual_two = layers[2](manual_one)
local stacked_out = stack(input)
close(stacked_out, manual_two, "encoder container forward")
local state = stack:state_dict()
assert(state["layers.1.self_attn.q_proj.weight"] ~= nil and state["layers.2.linear1.weight"] ~= nil)
local norm = nn.LayerNorm(4, options)
local normalized_stack = nn.TransformerEncoder(template, 2, { norm = norm })
local normalized_manual = norm(normalized_stack.layers[2](normalized_stack.layers[1](input:detach())))
close(normalized_stack(input:detach()), normalized_manual, "encoder norm option")

sm.no_grad(function() layers[1].linear1.weight:add_(1) end)
local state2 = stack:state_dict()
assert((state2["layers.1.linear1.weight"] - template.linear1.weight):abs():max():get() > 0.5)
assert((state2["layers.2.linear1.weight"] - template.linear1.weight):abs():max():get() == 0)
local fresh = nn.TransformerEncoder(nn.TransformerEncoderLayer(4, 2, { device = device, seed = 72, dropout = 0 }), 2)
fresh:load_state_dict(stack:state_dict())
close(fresh(input:detach()), stack(input:detach()), "encoder state roundtrip")
local positional_stack = nn.TransformerEncoder(template, 1, nn.LayerNorm(4, options))
close(positional_stack(input:detach()), positional_stack.norm(template(input:detach())), "encoder positional norm")
local factory_stack = nn.TransformerEncoder(function(index)
    return nn.TransformerEncoderLayer(4, 2, { device = device, seed = 80 + index, dropout = 0 })
end, 2)
assert((factory_stack.layers[1].linear1.weight - factory_stack.layers[2].linear1.weight):abs():max():get() > 1e-5)
check.fails("expects a TransformerEncoderLayer", function()
    nn.TransformerEncoder(nn.TransformerDecoderLayer(4, 2, options), 2)
end)
check.fails("num_layers must be a positive integer", function()
    nn.TransformerEncoder(template, 0)
end)
check.fails("unknown Transformer option", function()
    nn.TransformerEncoder(template, 1, { normalizer = norm })
end)

local decoder_template = nn.TransformerDecoderLayer(4, 2, { device = device, seed = 73, dropout = 0 })
local decoder_stack = nn.TransformerDecoder(decoder_template, 2)
local decoder_out = decoder_stack(target:detach(), memory:detach())
local decoder_manual = decoder_stack.layers[2](decoder_stack.layers[1](target:detach(), memory:detach()), memory:detach())
close(decoder_out, decoder_manual, "decoder container forward")
assert(decoder_stack:state_dict()["layers.2.cross_attn.out_proj.weight"] ~= nil)

-- Dropout is active in training mode and disabled for eval and JIT replay.
local regularized = nn.TransformerEncoderLayer(4, 2, { device = device, seed = 91, dropout = 0.5 })
regularized:train()
local regularized_one = regularized(input:detach())
local regularized_two = regularized(input:detach())
assert((regularized_one - regularized_two):abs():max():get() > 1e-5)
regularized:eval()
local eval_one = regularized(input:detach())
local compiled = sm.jit(regularized)
close(compiled(input:detach()), eval_one, "JIT eval dropout")
local encoder_zero = nn.TransformerEncoder(nn.TransformerEncoderLayer(4, 2, { device = device, seed = 92, dropout = 0 }), 2)
local encoder_jit = sm.jit(encoder_zero)
close(encoder_jit(input:detach()), encoder_zero(input:detach()), "JIT encoder container")
local decoder_jit = sm.jit(decoder_stack)
close(decoder_jit(target:detach(), memory:detach()), decoder_out, "JIT decoder container")
local mask_jit = sm.jit(masked_layer)
close(mask_jit(causal_input, mask4), causal_output, "JIT causal mask")
local bool_jit = sm.jit(encoder)
close(bool_jit(pair_reference, bool_pair), encoder(pair_reference, { mask = bool_pair }), "JIT bool mask")

-- A small encoder stack trains through the new container API.
local samples, time, width = 12, 4, 4
local values, labels = {}, {}
for sample = 1, samples do
    local label = (sample % 2) + 1
    for step = 1, time do
        for feature = 1, width do
            local signal = feature == 1 and (label == 1 and 1 or -1) or (step <= 2 and 0.5 or -0.5)
            values[#values + 1] = signal + ((sample * 3 + step * 5 + feature) % 7 - 3) * 0.03
        end
    end
    labels[sample] = label
end
local X = sm.tensor(values, { samples, time, width }, options)
local Y = sm.indices(labels, { samples }, options)
local classifier = nn.Module(function(self, batch)
    local hidden = self.encoder(batch)
    return self.head(hidden:mean(2))
end)
classifier:register_module("encoder", nn.TransformerEncoder(
    nn.TransformerEncoderLayer(width, 2, { device = device, seed = 101, dropout = 0.05, activation = "gelu" }), 2))
classifier:register_module("head", nn.Linear(width, 2, { device = device, seed = 102 }))
local optimizer = sm.optim.Adam(classifier:parameters(), { lr = 0.04, weight_decay = 0 })
local initial
for step = 1, 45 do
    optimizer:zero_grad()
    local loss = nn.cross_entropy(classifier(X), Y)
    if step == 1 then initial = loss:get() end
    loss:backward()
    optimizer:step()
end
local final = sm.no_grad(function() return nn.cross_entropy(classifier(X), Y):get() end)
assert(final < initial * 0.5 and final < 0.2, ("transformer classifier did not converge: %f -> %f"):format(initial, final))

-- Constructor and input validation.
check.fails("d_model must be a positive integer", function() nn.TransformerEncoderLayer(0, 2, options) end)
check.fails("width must be divisible by nhead", function() nn.TransformerEncoderLayer(5, 2, options) end)
check.fails("activation must be", function() nn.TransformerEncoderLayer(4, 2, { activation = "swish" }) end)
check.fails("unknown TransformerEncoderLayer option", function() nn.TransformerEncoderLayer(4, 2, { typo = true }) end)
check.fails("dropout must be a number in [0, 1)", function() nn.TransformerEncoderLayer(4, 2, { dropout = 1 }) end)
check.fails("expects [batch, time, 4]", function() encoder(random({ 2, 4 }, 111)) end)
check.fails("target and memory batch sizes must match", function()
    decoder(target:detach(), memory:detach():slice(1, 1, 1))
end)


-- Fused encoder-decoder Transformer wrapper ---------------------------------
local wrapper_fixture = dofile("tests/fixtures/transformer_wrapper.lua")
local function fixture_values(spec, format)
    local values = spec.values
    if format == "bool" then
        local converted = {}
        for index = 1, #values do converted[index] = values[index] == true end
        values = converted
    end
    return sm.tensor(values, spec.shape, { dtype = format or "float32", device = device })
end

local wrapper_tolerance = device == "cpu" and 2e-5 or 5e-5
for _, case in ipairs(wrapper_fixture.cases) do
    local config = wrapper_fixture.config
    local model = nn.Transformer(config.d_model, config.nhead, {
        num_encoder_layers = config.num_encoder_layers,
        num_decoder_layers = config.num_decoder_layers,
        dim_feedforward = config.dim_feedforward,
        dropout = config.dropout,
        activation = config.activation,
        layer_norm_eps = config.layer_norm_eps,
        decoder_causal = case.decoder_causal,
        seed = 9,
        device = device,
    })
    local state = {}
    for key, spec in pairs(wrapper_fixture.state) do state[key] = fixture_values(spec, "float32") end
    model:load_state_dict(state)
    local source = fixture_values(wrapper_fixture.src, "float32"):clone():requires_grad_()
    local target = fixture_values(wrapper_fixture.tgt, "float32"):clone():requires_grad_()
    local output
    if case.name == "plain" then
        output = model(source, target)
        close(output:detach(), model(source:detach(), target:detach(), {}), "Transformer empty options table")
    elseif case.name == "masks" then
        local masks = wrapper_fixture.masks
        local mask_tensors = {
            src_mask = fixture_values(masks.src_mask, "bool"),
            tgt_mask = fixture_values(masks.tgt_mask, "bool"),
            memory_mask = fixture_values(masks.memory_mask, "bool"),
            src_padding = fixture_values(masks.src_padding, "bool"),
            tgt_padding = fixture_values(masks.tgt_padding, "bool"),
            memory_padding = fixture_values(masks.memory_padding, "bool"),
        }
        output = model(source, target, {
            src_mask = mask_tensors.src_mask, tgt_mask = mask_tensors.tgt_mask,
            memory_mask = mask_tensors.memory_mask,
            src_key_padding_mask = mask_tensors.src_padding,
            tgt_key_padding_mask = mask_tensors.tgt_padding,
            memory_key_padding_mask = mask_tensors.memory_padding,
        })
        local positional = model(source:detach(), target:detach(),
            mask_tensors.src_mask, mask_tensors.tgt_mask, mask_tensors.memory_mask,
            mask_tensors.src_padding, mask_tensors.tgt_padding, mask_tensors.memory_padding)
        close(output:detach(), positional, "Transformer positional masks")
        local aliases = model(source:detach(), target:detach(), {
            src_mask = mask_tensors.src_mask, tgt_mask = mask_tensors.tgt_mask,
            cross_mask = mask_tensors.memory_mask,
            src_padding_mask = mask_tensors.src_padding,
            tgt_padding_mask = mask_tensors.tgt_padding,
            memory_padding_mask = mask_tensors.memory_padding,
        })
        close(output:detach(), aliases, "Transformer mask aliases")
        local cross_padding = model(source:detach(), target:detach(), {
            src_mask = mask_tensors.src_mask, tgt_mask = mask_tensors.tgt_mask,
            memory_mask = mask_tensors.memory_mask,
            src_key_padding_mask = mask_tensors.src_padding,
            tgt_key_padding_mask = mask_tensors.tgt_padding,
            cross_padding_mask = mask_tensors.memory_padding,
        })
        close(output:detach(), cross_padding, "Transformer cross_padding_mask alias")
    else
        output = model(source, target)
        assert(model.decoder_causal == true)
    end
    local actual_values = output:to_table({ flat = true })
    assert(#actual_values == #case.expected)
    for index = 1, #actual_values do
        assert(math.abs(actual_values[index] - case.expected[index]) <= wrapper_tolerance,
            ("Transformer wrapper %s output[%d] differs from PyTorch"):format(case.name, index))
    end
    if case.src_grad then
        local upstream = fixture_values(wrapper_fixture.upstream, "float32")
        local loss = (output * upstream):sum()
        loss:backward()
        local source_gradient = source.grad:to_table({ flat = true })
        local target_gradient = target.grad:to_table({ flat = true })
        assert(#source_gradient == #case.src_grad and #target_gradient == #case.tgt_grad)
        for index = 1, #source_gradient do
            assert(math.abs(source_gradient[index] - case.src_grad[index]) <= wrapper_tolerance * 4,
                "Transformer wrapper source gradient differs from PyTorch")
        end
        for index = 1, #target_gradient do
            assert(math.abs(target_gradient[index] - case.tgt_grad[index]) <= wrapper_tolerance * 4,
                "Transformer wrapper target gradient differs from PyTorch")
        end
        for _, parameter in ipairs(model:parameters()) do
            assert(parameter.grad ~= nil and parameter.grad:isfinite():all():get())
        end
    end
end

-- Wrapper fields, final norms, deterministic Xavier initialization, and state layout.
local wrapper = nn.Transformer(4, 2, {
    num_encoder_layers = 1, num_decoder_layers = 1, dim_feedforward = 6,
    dropout = 0, seed = 77, device = device,
})
assert(wrapper.d_model == 4 and wrapper.nhead == 2 and wrapper.norm_first == false)
assert(wrapper.encoder_causal == false and wrapper.decoder_causal == true)
assert(wrapper.encoder.norm ~= nil and wrapper.decoder.norm ~= nil)
assert(#wrapper.encoder.layers == 1 and #wrapper.decoder.layers == 1)
assert(wrapper.forward == nn.Transformer(4, 2, {
    num_encoder_layers = 1, num_decoder_layers = 1, dim_feedforward = 6,
    dropout = 0, seed = 77, device = device,
}).forward)
local wrapper_state = wrapper:state_dict()
assert(wrapper_state["encoder.layers.1.self_attn.q_proj.weight"] ~= nil)
assert(wrapper_state["encoder.norm.weight"] ~= nil)
assert(wrapper_state["decoder.layers.1.cross_attn.q_proj.weight"] ~= nil)
assert(wrapper_state["decoder.norm.weight"] ~= nil)
local same_seed = nn.Transformer(4, 2, {
    num_encoder_layers = 1, num_decoder_layers = 1, dim_feedforward = 6,
    dropout = 0, seed = 77, device = device,
})
close(same_seed(random({ 1, 2, 4 }, 401), random({ 1, 2, 4 }, 402)),
    wrapper(random({ 1, 2, 4 }, 401), random({ 1, 2, 4 }, 402)), "Transformer same seed")
local different_seed = nn.Transformer(4, 2, {
    num_encoder_layers = 1, num_decoder_layers = 1, dim_feedforward = 6,
    dropout = 0, seed = 78, device = device,
})
assert((different_seed.encoder.layers[1].linear1.weight - wrapper.encoder.layers[1].linear1.weight)
    :abs():max():get() > 1e-5, "Transformer different seeds should differ")
for _, parameter in ipairs(wrapper:parameters()) do
    local shape = parameter:shape()
    if #shape > 1 then
        local bound = math.sqrt(6 / (shape[1] + shape[2]))
        for _, value in ipairs(parameter:to_table({ flat = true })) do
            assert(math.abs(value) <= bound + 1e-6, "Transformer Xavier initialization out of range")
        end
    end
end
local wrapper_source = random({ 2, 3, 4 }, 403)
local wrapper_target = random({ 2, 4, 4 }, 404)
close(wrapper(wrapper_source, wrapper_target),
    wrapper.decoder(wrapper_target, wrapper.encoder(wrapper_source)),
    "Transformer single-call composition")
local roundtrip = nn.Transformer(4, 2, {
    num_encoder_layers = 1, num_decoder_layers = 1, dim_feedforward = 6,
    dropout = 0, seed = 99, device = device,
})
roundtrip:load_state_dict(wrapper:state_dict())
close(roundtrip(wrapper_source, wrapper_target), wrapper(wrapper_source, wrapper_target),
    "Transformer state roundtrip")

-- Bias disable, pre-norm, and option propagation.
local no_bias_wrapper = nn.Transformer(4, 2, {
    num_encoder_layers = 1, num_decoder_layers = 1, dropout = 0, bias = false,
    seed = 81, device = device,
})
local no_bias_state = no_bias_wrapper:state_dict()
assert(no_bias_state["encoder.layers.1.self_attn.q_proj.bias"] == nil)
assert(no_bias_state["encoder.layers.1.linear1.bias"] == nil)
assert(no_bias_state["encoder.norm.bias"] == nil and no_bias_state["decoder.norm.bias"] == nil)
assert(no_bias_wrapper(wrapper_source, wrapper_target):shape()[3] == 4)
local pre_norm_wrapper = nn.Transformer(4, 2, {
    num_encoder_layers = 1, num_decoder_layers = 1, dropout = 0, norm_first = true,
    seed = 82, device = device,
})
assert(pre_norm_wrapper.norm_first == true)
assert(pre_norm_wrapper.encoder.layers[1].norm_first == true)
assert(pre_norm_wrapper.decoder.layers[1].norm_first == true)
close(pre_norm_wrapper(wrapper_source, wrapper_target),
    pre_norm_wrapper.decoder(wrapper_target, pre_norm_wrapper.encoder(wrapper_source)),
    "Transformer pre-norm composition")

-- Causal defaults: target prefix is causal; encoder is bidirectional by default.
local causal_model = nn.Transformer(4, 2, {
    num_encoder_layers = 1, num_decoder_layers = 1, dim_feedforward = 6,
    dropout = 0, seed = 83, device = device,
})
local future_target = sm.concat({
    wrapper_target:slice(2, 1, 2), wrapper_target:slice(2, 3, 4) * 2 + 1,
}, 2)
local base_output = causal_model(wrapper_source, wrapper_target)
local future_output = causal_model(wrapper_source, future_target)
close(base_output:slice(2, 1, 2), future_output:slice(2, 1, 2), "Transformer causal decoder prefix")
assert((base_output:slice(2, 3, 4) - future_output:slice(2, 3, 4)):abs():max():get() > 1e-4)
local noncausal_model = nn.Transformer(4, 2, {
    num_encoder_layers = 1, num_decoder_layers = 1, dim_feedforward = 6,
    dropout = 0, seed = 83, decoder_causal = false, device = device,
})
noncausal_model:load_state_dict(causal_model:state_dict())
local noncausal_base = noncausal_model(wrapper_source, wrapper_target)
local noncausal_future = noncausal_model(wrapper_source, future_target)
assert((noncausal_base:slice(2, 1, 2) - noncausal_future:slice(2, 1, 2)):abs():max():get() > 1e-4,
    "decoder_causal=false should read future target tokens")
local future_source = sm.concat({
    wrapper_source:slice(2, 1, 2), wrapper_source:slice(2, 3, 3) * 3 + 1,
}, 2)
local bidirectional_prefix = causal_model.encoder(wrapper_source):slice(2, 1, 2)
local changed_prefix = causal_model.encoder(future_source):slice(2, 1, 2)
assert((bidirectional_prefix - changed_prefix):abs():max():get() > 1e-4,
    "encoder should be bidirectional by default")
local causal_encoder = nn.Transformer(4, 2, {
    num_encoder_layers = 1, num_decoder_layers = 1, dim_feedforward = 6,
    dropout = 0, seed = 84, encoder_causal = true, device = device,
})
causal_encoder:load_state_dict(causal_model:state_dict())
close(causal_encoder.encoder(wrapper_source):slice(2, 1, 2),
    causal_encoder.encoder(future_source):slice(2, 1, 2), "Transformer causal encoder prefix")

-- Custom encoder/decoder modules, forwarded masks, and rank>1 reset behavior.
local captured = {}
local custom_encoder = nn.Module(function(self, input, mask, padding)
    captured.encoder_mask, captured.encoder_padding = mask, padding
    return self.proj(input)
end)
custom_encoder:register_module("proj", nn.Linear(4, 4, { seed = 201, device = device }))
local custom_decoder = nn.Module(function(self, target_input, memory, tgt_mask, memory_mask,
    tgt_padding, memory_padding)
    captured.decoder_masks = { tgt_mask, memory_mask, tgt_padding, memory_padding }
    captured.decoder_memory = memory
    return self.proj(target_input)
end)
custom_decoder:register_module("proj", nn.Linear(4, 4, { seed = 202, device = device }))
local original_encoder_weight = custom_encoder.proj.weight:clone()
local original_encoder_bias = custom_encoder.proj.bias:clone()
local custom_wrapper = nn.Transformer(4, 2, {
    custom_encoder = custom_encoder, custom_decoder = custom_decoder,
    seed = 85, device = device,
})
assert(custom_wrapper.encoder == custom_encoder and custom_wrapper.decoder == custom_decoder)
assert((custom_encoder.proj.weight - original_encoder_weight):abs():max():get() > 1e-4,
    "Transformer should Xavier-reset rank>1 custom parameters")
close(custom_encoder.proj.bias, original_encoder_bias, "Transformer leaves rank-1 custom biases unchanged")
local custom_src_mask = sm.zeros({ 3, 3 }, options)
local custom_tgt_mask = sm.zeros({ 4, 4 }, options)
local custom_memory_mask = sm.zeros({ 4, 3 }, options)
local custom_src_padding = sm.zeros({ 2, 3 }, options)
local custom_tgt_padding = sm.zeros({ 2, 4 }, options)
local custom_memory_padding = sm.zeros({ 2, 3 }, options)
local custom_out = custom_wrapper(wrapper_source, wrapper_target, {
    src_mask = custom_src_mask, tgt_mask = custom_tgt_mask, memory_mask = custom_memory_mask,
    src_key_padding_mask = custom_src_padding, tgt_key_padding_mask = custom_tgt_padding,
    memory_key_padding_mask = custom_memory_padding,
})
assert(captured.encoder_mask == custom_src_mask and captured.encoder_padding == custom_src_padding)
assert(captured.decoder_masks[1] == custom_tgt_mask and captured.decoder_masks[2] == custom_memory_mask
    and captured.decoder_masks[3] == custom_tgt_padding and captured.decoder_masks[4] == custom_memory_padding)
close(captured.decoder_memory, custom_encoder.proj(wrapper_source), "Transformer custom encoder memory")
local custom_expected = custom_decoder.proj(wrapper_target)
close(custom_out, custom_expected, "Transformer custom modules")

-- Dropout training/eval behavior and JIT replay.
local drop_wrapper = nn.Transformer(4, 2, {
    num_encoder_layers = 1, num_decoder_layers = 1, dim_feedforward = 6,
    dropout = 0.4, seed = 86, device = device,
})
drop_wrapper:train()
local drop_one = drop_wrapper(wrapper_source, wrapper_target)
local drop_two = drop_wrapper(wrapper_source, wrapper_target)
assert((drop_one - drop_two):abs():max():get() > 1e-5)
drop_wrapper:eval()
close(drop_wrapper(wrapper_source, wrapper_target), drop_wrapper(wrapper_source, wrapper_target),
    "Transformer eval mode deterministic")
local wrapper_jit = sm.jit(wrapper)
close(wrapper_jit(wrapper_source, wrapper_target), wrapper(wrapper_source, wrapper_target),
    "Transformer JIT replay")
local jit_src_mask = sm.zeros({ 3, 3 }, options)
close(wrapper_jit(wrapper_source, wrapper_target, jit_src_mask),
    wrapper(wrapper_source, wrapper_target, jit_src_mask), "Transformer JIT positional mask")

-- Forward and constructor validation.
check.fails("d_model must be a positive integer", function() nn.Transformer(0, 2, options) end)
check.fails("nhead must be a positive integer", function() nn.Transformer(4, 0, options) end)
check.fails("width must be divisible by nhead", function() nn.Transformer(5, 2, options) end)
check.fails("unknown Transformer option", function() nn.Transformer(4, 2, { typo = true }) end)
check.fails("num_encoder_layers must be a positive integer", function()
    nn.Transformer(4, 2, { num_encoder_layers = 0 })
end)
check.fails("num_decoder_layers must be a positive integer", function()
    nn.Transformer(4, 2, { num_decoder_layers = 0 })
end)
check.fails("dim_feedforward must be a positive integer", function()
    nn.Transformer(4, 2, { dim_feedforward = 0 })
end)
check.fails("dropout must be a number in [0, 1)", function() nn.Transformer(4, 2, { dropout = 1 }) end)
check.fails("activation must be", function() nn.Transformer(4, 2, { activation = "swish" }) end)
check.fails("layer_norm_eps must be positive and finite", function()
    nn.Transformer(4, 2, { layer_norm_eps = 0 })
end)
check.fails("norm_first must be a boolean", function() nn.Transformer(4, 2, { norm_first = 1 }) end)
check.fails("bias must be a boolean", function() nn.Transformer(4, 2, { bias = 1 }) end)
check.fails("encoder_causal must be a boolean", function()
    nn.Transformer(4, 2, { encoder_causal = 1 })
end)
check.fails("decoder_causal must be a boolean", function()
    nn.Transformer(4, 2, { decoder_causal = 1 })
end)
check.fails("custom_encoder must be a Snowmoon module", function()
    nn.Transformer(4, 2, { custom_encoder = {} })
end)
check.fails("custom_decoder must be a Snowmoon module", function()
    nn.Transformer(4, 2, { custom_decoder = {} })
end)
check.fails("seed must be an integer", function() nn.Transformer(4, 2, { seed = 0 }) end)
check.fails("Transformer expects src with shape", function()
    wrapper(random({ 2, 4 }, 501), wrapper_target)
end)
check.fails("Transformer expects target with shape", function()
    wrapper(wrapper_source, random({ 2, 3, 5 }, 502))
end)
check.fails("Transformer source and target batch sizes must match", function()
    wrapper(wrapper_source, wrapper_target:slice(1, 1, 1))
end)
check.fails("unknown Transformer forward option", function()
    wrapper(wrapper_source, wrapper_target, { typo = true })
end)
check.fails("cannot combine a table with positional masks", function()
    wrapper(wrapper_source, wrapper_target, { src_mask = pair }, pair)
end)
check.fails("was specified more than once", function()
    wrapper(wrapper_source, wrapper_target, {
        src_key_padding_mask = padding, src_padding_mask = padding,
    })
end)
check.fails("accepts at most 6 positional arguments", function()
    wrapper(wrapper_source, wrapper_target, nil, nil, nil, nil, nil, nil, nil)
end)
check.fails("shape must be", function()
    wrapper(wrapper_source, wrapper_target, { tgt_mask = sm.zeros({ 3, 3 }, options) })
end)

print("PASS " .. device .. " Transformer encoder/decoder layers, containers, masks, dropout, JIT, and training")
