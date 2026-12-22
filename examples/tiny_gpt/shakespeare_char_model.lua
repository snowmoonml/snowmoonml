-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local random = require("snowmoon.core.random")
local nn = sm.nn

local function exact_gelu(x)
    return nn.gelu(x, "none")
end

local function normal_(parameter, deviation, draw)
    local values = {}
    local count = parameter:numel()
    for i = 1, count, 2 do
        local radius = deviation * math.sqrt(-2 * math.log(draw()))
        local angle = 2 * math.pi * draw()
        values[i] = radius * math.cos(angle)
        if i < count then values[i + 1] = radius * math.sin(angle) end
    end
    parameter:copy_(sm.tensor(values, parameter:shape(), { device = parameter:device() }))
end

local function block_forward(self, hidden, drop, probability, dropout_seed)
    local shape = hidden:shape()
    local attention = self.attention(self.attention_norm(hidden), probability, dropout_seed)
    hidden = hidden + (drop and drop(attention) or attention)
    local projection = self.expand(self.feed_norm(hidden):reshape({ shape[1] * shape[2], shape[3] }))
    local residual
    if self.remat then
        residual = nn.gelu_linear(projection, self.contract.weight, self.contract.bias)
    else
        residual = self.contract(self.activate(projection))
    end
    residual = residual:reshape(shape)
    return hidden + (drop and drop(residual) or residual)
end

local function model_forward(self, tokens, draw)
    local drop, draw_seed
    if draw and self.dropout > 0 then
        draw_seed = function() return math.floor(draw() * 2^32) end
        drop = function(value) return nn.dropout(value, self.dropout, draw_seed()) end
    end
    local batch, time = unpack(tokens:shape())
    local position = time == self.context and self.ids or self.ids:slice(1, 1, time)
    local hidden = self.tokens(tokens) + self.positions(position)
    if drop then hidden = drop(hidden) end
    local probability = draw_seed and self.dropout
    for _, block in ipairs(self.blocks) do
        hidden = block(hidden, drop, probability, draw_seed and draw_seed())
    end
    return self.final_norm(hidden):reshape({ batch * time, self.width }):matmul(self.tokens.weight:transpose(1, 2))
end

return function(vocabulary, config, device)
    local width, context = config.width, config.context
    local tokens = nn.Embedding(vocabulary, width, 1337, device)
    local positions = nn.Embedding(context, width, 1338, device)
    local final = nn.LayerNorm(width, nil, device, false)
    local activate = config.profile and config.profile.wrap("gelu", exact_gelu) or exact_gelu
    if config.profile then final.forward = config.profile.wrap("layer_norm", final.forward) end
    local blocks = {}
    local model = nn.Module(model_forward):register_module("tokens", tokens)
        :register_module("positions", positions):register_module("final_norm", final)
    local initialize = random(config.seed or 1337)
    local residual_std = 0.02 / math.sqrt(2 * config.layers)
    sm.no_grad(function()
        normal_(tokens.weight, 0.02, initialize)
        normal_(positions.weight, 0.02, initialize)
        for layer = 1, config.layers do
            local norm1 = nn.LayerNorm(width, nil, device, false)
            local norm2 = nn.LayerNorm(width, nil, device, false)
            local attention = nn.Attention(width, { heads = config.heads, context = context, bias = false,
                seed = 1338 + layer * 4, device = device, tiled_attention = config.attention_kernel == "tiled" })
            local expand = nn.Linear(width, 4 * width, 1340 + layer * 4, device, false)
            local contract = nn.Linear(4 * width, width, 1341 + layer * 4, device, false)
            if config.profile then
                norm1.forward = config.profile.wrap("layer_norm", norm1.forward)
                norm2.forward = config.profile.wrap("layer_norm", norm2.forward)
                attention.forward = config.profile.wrap("attention", attention.forward)
                expand.forward = config.profile.wrap("feedforward_linear", expand.forward)
                contract.forward = config.profile.wrap("feedforward_linear", contract.forward)
            end
            local qkv_weight, project_weight = unpack(attention:parameters())
            normal_(qkv_weight, 0.02, initialize)
            normal_(project_weight, residual_std, initialize)
            normal_(expand.weight, 0.02, initialize)
            normal_(contract.weight, residual_std, initialize)

            local block = nn.Module(block_forward):register_module("attention_norm", norm1)
                :register_module("attention", attention):register_module("feed_norm", norm2)
                :register_module("expand", expand):register_module("contract", contract)
            block.activate = activate
            block.remat = config.remat ~= nil and config.remat ~= "off"
            blocks[layer] = block
            model:register_module("block" .. layer, block)
        end
    end)
    model.blocks = blocks
    model.context, model.width, model.dropout = context, width, config.dropout
    local ids = sm.arange(1, context + 1, { device = device, dtype = "int32" })
    return model:register_buffer("ids", ids, { persistent = false })
end
