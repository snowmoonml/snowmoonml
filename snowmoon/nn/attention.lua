local Linear = require("snowmoon.nn.linear")
local Module = require("snowmoon.nn.module")
local inference = require("snowmoon.ops.composites.attention_inference")
local causal_softmax = require("snowmoon.ops.composites.causal_softmax")
local tiled_attention = require("snowmoon.ops.composites.tiled_attention")
local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local tensor = require("snowmoon.core.tensor")
local tape = require("snowmoon.autograd.tape")

local function packed(value, shape)
    local state = tensor.state(value)
    local contiguous = layout.is_contiguous(state) and value or value:to(state.buffer.device)
    return contiguous:reshape(shape)
end

local function head(components, component)
    return components:select(3, component):permute({ 1, 3, 2, 4 })
end

local function scaled_attention(query, key, value, causal, divisor, dropout, seed)
    if dropout == nil and not capture.current() and not tape.recording() and inference.supported(query) then
        return inference.call(query, key, value, divisor)
    end
    local scores = query:matmul(key:transpose(3, 4))
    local weights
    if type(dropout) == "number" then
        weights = causal_softmax(scores, divisor, causal, dropout, seed)
    else
        weights = causal_softmax(scores, divisor, causal)
        if dropout then weights = dropout(weights) end
    end
    return weights:matmul(value)
end

local function scaled_attention_tiled(query, key, value, causal, divisor, dropout, seed)
    if not capture.current() and tape.recording() and (dropout == nil or type(dropout) == "number") then
        return tiled_attention.call(query, key, value, divisor, dropout, seed, true, true)
    end
    return scaled_attention(query, key, value, causal, divisor, dropout, seed)
end

local function forward(self, input, dropout, seed)
    local shape = input:shape()
    local batch, time = shape[1], shape[2]
    local width, heads, depth, context = self._width, self._heads, self._depth, self._context
    assert(#shape == 3 and batch > 0 and time > 0 and time <= context and shape[3] == width,
        "Attention expects [batch, time, width] within its context")
    local components = self._qkv(packed(input, { batch * time, width })):reshape({ batch, time, 3, heads, depth })
    local query, key, value = head(components, 1), head(components, 2), head(components, 3)
    local output = self._scaled_attention(query, key, value, self._causal, math.sqrt(depth), dropout, seed)
    local merged = output:permute({ 1, 3, 2, 4 })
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
    if options.tiled_attention then
        assert(options.device == "cuda" and depth == 64, "tiled attention requires CUDA and head width 64")
        assert(tiled_attention.supported(), "tiled attention requires an Ampere or newer CUDA target")
    end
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

    local layer = Module(forward):register_module("qkv", qkv):register_module("project", project)
        :register_buffer("_causal", causal, { persistent = false })
    layer._width, layer._heads, layer._depth, layer._context = width, heads, depth, context
    layer._qkv, layer._project = qkv, project
    layer._scaled_attention = options.tiled_attention and scaled_attention_tiled or scaled_attention
    return layer
end
