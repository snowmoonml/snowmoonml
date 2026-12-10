local sm = require("snowmoon")
local nn = sm.nn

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

    local values = {}
    for position = 1, context do
        values[position] = position
    end
    local position_ids = sm.tensor(values, nil, { device = device })
    local children = { tokens, positions, attention_norm, attention, feed_norm, expand, contract, final_norm, head }

    return nn.Module(function(_, input)
        local shape = input:shape()
        local batch, time = shape[1], shape[2]
        assert(#shape == 2 and batch > 0 and time > 0 and time <= context,
            "tiny GPT expects token IDs shaped [batch, time] within its context")
        local ids = time == context and position_ids or position_ids:slice(1, 1, time)
        local hidden = tokens(input) + positions(ids)
        hidden = hidden + attention(attention_norm(hidden))
        local flat = feed_norm(hidden):reshape({ batch * time, width })
        local residual = contract(nn.gelu(expand(flat))):reshape({ batch, time, width })
        local output = final_norm(hidden + residual):reshape({ batch * time, width })
        return head(output):reshape({ batch, time, vocabulary })
    end, nil, children)
end
