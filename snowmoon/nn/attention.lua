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

local function head(components, component)
    return components:select(3, component):permute({ 1, 3, 2, 4 })
end

local function forward(self, input, dropout)
    local shape = input:shape()
    local batch, time = shape[1], shape[2]
    local width, heads, depth, context = self._width, self._heads, self._depth, self._context
    assert(#shape == 3 and batch > 0 and time > 0 and time <= context and shape[3] == width,
        "Attention expects [batch, time, width] within its context")
    local components = self._qkv(packed(input, { batch * time, width })):reshape({ batch, time, 3, heads, depth })
    local query, key, value = head(components, 1), head(components, 2), head(components, 3)
    local scores = query:matmul(key:transpose(3, 4)) / math.sqrt(depth)
    local causal = self._causal
    local mask = time == context and causal or causal:slice(1, 1, time):slice(2, 1, time)
    local weights = softmax(op("where", mask, scores, -math.huge), 4)
    if dropout then weights = dropout(weights) end
    local merged = weights:matmul(value):permute({ 1, 3, 2, 4 })
    return self._project(packed(merged, { batch * time, width })):reshape(shape)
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
    local qkv = Linear(width, 3 * width, options.seed, options.device, options.bias)
    local projection_seed = options.seed and options.seed % 2147483646 + 1
    local project = Linear(width, width, projection_seed, options.device, options.bias)

    local layer = Module(forward, nil, { qkv, project })
    layer._width, layer._heads, layer._depth, layer._context = width, heads, depth, context
    layer._qkv, layer._project, layer._causal = qkv, project, causal
    return layer
end
