local Linear = require("snowmoon.nn.linear")
local Module = require("snowmoon.nn.module")
local layout = require("snowmoon.core.layout")
local op = require("snowmoon.ops.registry").call
local softmax = require("snowmoon.ops.composites.softmax")
local tensor = require("snowmoon.core.tensor")

local function packed(value, shape)
    local state = tensor.state(value)
    local contiguous = layout.is_contiguous(state) and value or value:to(state.buffer.device)
    return contiguous:reshape(shape)
end

return function(width, options)
    assert(type(options) == "table", "Attention expects heads and context options")
    local heads, context = options.heads, options.context
    assert(type(width) == "number" and width >= 1 and width % 1 == 0, "Attention width must be a positive integer")
    assert(type(heads) == "number" and heads >= 1 and heads % 1 == 0 and width % heads == 0,
        "Attention head count must divide its width")
    assert(type(context) == "number" and context >= 1 and context % 1 == 0, "Attention context must be a positive integer")

    local depth = width / heads
    local values = {}
    for row = 1, context do
        for column = 1, context do
            values[#values + 1] = column <= row and 1 or 0
        end
    end
    local causal = tensor.new(values, { context, context }, { device = options.device })
    local qkv = Linear(width, 3 * width, options.seed, options.device)
    local projection_seed = options.seed and options.seed % 2147483646 + 1
    local project = Linear(width, width, projection_seed, options.device)

    return Module(function(_, input)
        local shape = input:shape()
        local batch, time = shape[1], shape[2]
        assert(#shape == 3 and batch > 0 and time > 0 and time <= context and shape[3] == width,
            "Attention expects [batch, time, width] within its context")
        local components = qkv(packed(input, { batch * time, width })):reshape({ batch, time, 3, heads, depth })
        local function head(component)
            return components:select(3, component):permute({ 1, 3, 2, 4 })
        end
        local query, key, value = head(1), head(2), head(3)
        local scores = query:matmul(key:transpose(3, 4)) / math.sqrt(depth)
        local mask = time == context and causal or causal:slice(1, 1, time):slice(2, 1, time)
        local weights = softmax(op("where", mask, scores, -math.huge), 4)
        local merged = weights:matmul(value):permute({ 1, 3, 2, 4 })
        return project(packed(merged, { batch * time, width })):reshape(shape)
    end, nil, { qkv, project })
end
