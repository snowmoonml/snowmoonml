-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local nn = sm.nn

local function forward(self, input)
    local shape = input:shape()
    local batch, time = shape[1], shape[2]
    local context, width = self.context, self.width
    assert(#shape == 2 and batch > 0 and time > 0 and time <= context,
        "tiny GPT expects token IDs shaped [batch, time] within its context")
    local ids = time == context and self.position_ids or self.position_ids:slice(1, 1, time)
    local hidden = self.tokens(input) + self.positions(ids)
    hidden = hidden + self.attention(self.attention_norm(hidden))
    local flat = self.feed_norm(hidden):reshape({ batch * time, width })
    local residual = self.contract(nn.gelu(self.expand(flat))):reshape({ batch, time, width })
    local output = self.final_norm(hidden + residual):reshape({ batch * time, width })
    return self.head(output):reshape({ batch, time, self.vocabulary })
end

return function(vocabulary, context, width, heads, device)
    local tokens = nn.Embedding(vocabulary, width, 1729, device)
    local positions = nn.Embedding(context, width, 1730, device)
    local attention_norm = nn.LayerNorm(width, nil, device)
    local attention = nn.Attention(width, { context = context, heads = heads, seed = 1731, device = device })
    local feed_norm = nn.LayerNorm(width, nil, device)
    local expand = nn.Linear(width, 4 * width, 1733, device)
    local contract = nn.Linear(4 * width, width, 1734, device)
    local final_norm = nn.LayerNorm(width, nil, device)
    local head = nn.Linear(width, vocabulary, 1735, device)
    -- Keep initial logits near zero so the untrained model starts near uniform.
    sm.no_grad(function() head.weight:mul_(0.1) end)

    local model = nn.Module(forward):register_module("tokens", tokens):register_module("positions", positions)
        :register_module("attention_norm", attention_norm):register_module("attention", attention)
        :register_module("feed_norm", feed_norm):register_module("expand", expand):register_module("contract", contract)
        :register_module("final_norm", final_norm):register_module("head", head)
    model.context, model.width, model.vocabulary = context, width, vocabulary
    local ids = sm.arange(1, context + 1, { device = device, dtype = "int32" })
    return model:register_buffer("position_ids", ids, { persistent = false })
end
