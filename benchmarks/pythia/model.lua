-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local lookup = require("snowmoon.ops.registry").call
local nn = sm.nn

local width, heads, head_width, rotary_width = 128, 4, 32, 8
local vocabulary, depth = 50304, 6

local function linear(input, output, device, use_bias)
    local options = { device = device, requires_grad = true }
    local layer = nn.Module(function(self, x)
        local y = x:matmul(self.weight:transpose(1, 2))
        return self.bias and y + self.bias or y
    end):register_parameter("weight", sm.zeros({ output, input }, options))
    if use_bias ~= false then layer:register_parameter("bias", sm.zeros({ output }, options)) end
    return layer
end

local function attention(self, input, rotary)
    local batch, time = unpack(input:shape())
    local packed = self.query_key_value(input):reshape({ batch, time, heads, 3 * head_width }):permute({ 1, 3, 2, 4 })
    local query = nn.rope(packed:slice(4, 1, head_width), rotary)
    local key = nn.rope(packed:slice(4, head_width + 1, 2 * head_width), rotary)
    local value = packed:slice(4, 2 * head_width + 1, 3 * head_width)
    local attended = nn.scaled_dot_product_attention(query, key, value, { causal = true })
        :permute({ 1, 3, 2, 4 }):to(input:device()):reshape({ batch, time, width })
    return self.dense(attended), query
end

local function layer(self, input, rotary, observe)
    local attn, query = self.attention(self.input_layernorm(input), rotary)
    local mlp = self.mlp.dense_4h_to_h(nn.gelu(self.mlp.dense_h_to_4h(self.post_attention_layernorm(input)), "none"))
    local output = mlp + attn + input
    if observe then
        observe("query", query)
        observe("attention", attn)
        observe("mlp", mlp)
        observe("residual", output)
    end
    return output
end

return function(context, device)
    local tables = nn.rope_tables(context, { dims = rotary_width, device = device })

    local embedding = nn.Module(function(self, ids) return lookup("embedding_lookup", self.weight, ids) end)
        :register_parameter("weight", sm.zeros({ vocabulary, width }, { device = device, requires_grad = true }))
    local layers = nn.Module(function() end)
    local backbone = nn.Module(function(self, ids, observe)
        local hidden = self.embed_in(ids)
        if observe then observe("embedding", hidden) end
        local time = ids:shape()[2]
        local rotary = { tables = time == context and tables or tables:slice(1, 1, time) }
        for i = 0, depth - 1 do hidden = self.layers[tostring(i)](hidden, rotary, observe) end
        return self.final_layer_norm(hidden)
    end):register_module("embed_in", embedding):register_module("layers", layers)
        :register_module("final_layer_norm", nn.LayerNorm(width, 1e-5, device))
    for i = 0, depth - 1 do
        local attn = nn.Module(attention):register_module("query_key_value", linear(width, 3 * width, device))
            :register_module("dense", linear(width, width, device))
        local mlp = nn.Module(function() end):register_module("dense_h_to_4h", linear(width, 4 * width, device))
            :register_module("dense_4h_to_h", linear(4 * width, width, device))
        local block = nn.Module(layer):register_module("attention", attn):register_module("mlp", mlp)
            :register_module("input_layernorm", nn.LayerNorm(width, 1e-5, device))
            :register_module("post_attention_layernorm", nn.LayerNorm(width, 1e-5, device))
        layers:register_module(tostring(i), block)
    end
    return nn.Module(function(self, ids, observe)
        return self.embed_out(self.gpt_neox(ids, observe)):reshape({ ids:numel(), vocabulary })
    end):register_module("gpt_neox", backbone):register_module("embed_out", linear(width, vocabulary, device, false))
end
