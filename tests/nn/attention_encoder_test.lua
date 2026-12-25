-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local nn = sm.nn
local check = require("tests.check")

local device = arg[1] or "cpu"
local function input(values, shape)
    return sm.tensor(values, shape, { device = device })
end

local layer = nn.Attention(4, { heads = 2, context = 4, seed = 1729, device = device, causal = false })
assert(layer.causal == false)
local values = {}
for index = 1, 4 * 4 do values[index] = ((index * 7) % 13 - 6) / 6 end
local x = input(values, { 1, 4, 4 })

local prefix = layer(x:slice(2, 1, 2)):slice(2, 1, 2)
local full = layer(x):slice(2, 1, 2)
assert((prefix - full):abs():max():get() > 1e-4, "non-causal attention must read future tokens")
local causal = nn.Attention(4, { heads = 2, context = 4, seed = 1729, device = device })
local causal_prefix = causal(x:slice(2, 1, 2))
local causal_full = causal(x):slice(2, 1, 2)
assert((causal_prefix - causal_full):abs():max():get() < 1e-6)
check.gradient(function(t) return layer(t) end, { input(values, { 1, 4, 4 }) })

local pad = input({ 0, 0, 1, 0 }, { 1, 4 })
local masked = layer(x, { padding_mask = pad })
check.tensor(masked:select(2, 3):to("cpu"), { 1, 4 }, { 0, 0, 0, 0 })
check.gradient(function(t) return layer(t, { padding_mask = pad }) end, { input(values, { 1, 4, 4 }) })
local pairwise = sm.tensor({ 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1 }, { 4, 4 }, { device = device })
local blocked = layer(x, { attention_mask = pairwise })
assert(blocked:shape()[1] == 1 and blocked:shape()[2] == 4)
check.gradient(function(t) return layer(t, { attention_mask = pairwise }) end, { input(values, { 1, 4, 4 }) })

local cache = nn.KVCache({ batch = 1, heads = 2, key_depth = 2, capacity = 4, device = device })
check.fails("causal", function() layer(x, { cache = cache }) end)
check.fails("causal=true", function()
    nn.Attention(4, { heads = 2, context = 3, device = device, causal = false, tiled_attention = true })
end)
check.fails("Attention causal must be a boolean", function()
    nn.Attention(4, { heads = 2, context = 3, device = device, causal = "no" })
end)
check.fails("Attention expects [batch, time, width]", function()
    nn.Attention(4, { heads = 2, context = 3, device = device, causal = false })(input({ 1, 2 }, { 1, 2 }))
end)

local compiled = sm.jit(layer)
assert((compiled(x) - layer(x)):abs():max():get() < 1e-6)

local data, labels = {}, {}
for index = 1, 12 do
    local label = (index % 2) + 1
    for time = 1, 4 do
        for dimension = 1, 2 do
            local base = dimension == 1 and (label == 1 and 1 or -1) or (time <= 2 and 1 or -1)
            data[#data + 1] = base + ((index * 3 + time * 5 + dimension) % 7 - 3) * 0.03
        end
    end
    labels[index] = label
end
local X = input(data, { 12, 4, 2 })
local Y = sm.indices(labels, { 12 }, { device = device })
local model = nn.Module(function(self, input_tensor)
    local h = self.inp(input_tensor)
    local h2 = self.ln(h + self.attn(h))
    return self.head(h2:mean(2))
end)
model:register_module("inp", nn.Linear(2, 4, { seed = 21, device = device }))
model:register_module("attn", nn.Attention(4, { heads = 2, context = 4, seed = 22, device = device, causal = false }))
model:register_module("ln", nn.LayerNorm(4, nil, device))
model:register_module("head", nn.Linear(4, 2, { seed = 23, device = device }))
local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.05, weight_decay = 0 })
local initial
for step = 1, 80 do
    optimizer:zero_grad()
    local loss = nn.cross_entropy(model(X), Y)
    if step == 1 then initial = loss:get() end
    loss:backward()
    optimizer:step()
end
local final = sm.no_grad(function() return nn.cross_entropy(model(X), Y):get() end)
assert(final < initial * 0.2, "non-causal encoder failed to learn its synthetic task")
do
    local bf_layer = nn.TransformerEncoderLayer(2, 1, { seed = 21, device = device, dim_feedforward = 2, dropout = 0 })
    local ref_layer = nn.TransformerEncoderLayer(2, 1, { seed = 21, device = device, dim_feedforward = 2, dropout = 0 })
    local raw = input({ 1, 2, 3, 4, 5, 6, -1, 0.5, 2, -2, 1, 0.25 }, { 2, 3, 2 }):cast("bfloat16")
    local bf_input = raw:requires_grad_()
    local bf_output = bf_layer(bf_input)
    assert(bf_output:dtype() == "bfloat16")
    local ref_output = ref_layer(raw:detach():cast("float32")):cast("bfloat16")
    assert((bf_output:cast("float32") - ref_output:cast("float32")):abs():max():get() == 0)
    bf_output:cast("float32"):sum():backward()
    assert(bf_input.grad and bf_input.grad:dtype() == "float32" and bf_input.grad:isfinite():all():get())
    local encoder = nn.TransformerEncoder(bf_layer, 2)
    local encoded = encoder(raw:detach())
    assert(encoded:dtype() == "bfloat16")
    local transformer = nn.Transformer(2, 1, { device = device, dim_feedforward = 2, dropout = 0,
        num_encoder_layers = 1, num_decoder_layers = 1 })
    local src = input({ 1, 2, 3, 4, 5, 6 }, { 1, 3, 2 }):cast("bfloat16")
    local tgt = input({ 6, 5, 4, 3, 2, 1 }, { 1, 3, 2 }):cast("bfloat16")
    assert(transformer(src, tgt):dtype() == "bfloat16")
end
print("PASS " .. device .. " non-causal Attention, masks, gradients, JIT, and encoder training")
