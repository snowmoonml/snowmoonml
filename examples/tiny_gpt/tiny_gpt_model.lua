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

    local values = {}
    for position = 1, context do
        values[position] = position
    end
    local children = { tokens, positions, attention_norm, attention, feed_norm, expand, contract, final_norm, head }

    local model = nn.Module(forward, nil, children)
    model.context, model.width, model.vocabulary = context, width, vocabulary
    model.position_ids = sm.tensor(values, nil, { device = device })
    model.tokens, model.positions = tokens, positions
    model.attention, model.attention_norm = attention, attention_norm
    model.feed_norm, model.expand, model.contract = feed_norm, expand, contract
    model.final_norm, model.head = final_norm, head
    return model
end
