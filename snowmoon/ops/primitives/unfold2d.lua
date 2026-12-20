local cpu = require("snowmoon.backend.cpu.elementwise")
local cuda = require("snowmoon.backend.cuda.cast")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

local function shape(inputs, kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w)
    local batch, height, width, channels = unpack(inputs[1].shape)
    dilation_h, dilation_w = dilation_h or 1, dilation_w or 1
    local span_h, span_w = (kernel_h - 1) * dilation_h + 1, (kernel_w - 1) * dilation_w + 1
    assert(span_h < 2^53 and span_w < 2^53, "dilated window exceeds exact integer range")
    local padded_h, padded_w = height + 2 * pad_h, width + 2 * pad_w
    local out_h = math.max(0, 1 + math.floor((padded_h - span_h) / stride_h))
    local out_w = math.max(0, 1 + math.floor((padded_w - span_w) / stride_w))
    return {
        shape = { batch, out_h, out_w, kernel_h, kernel_w, channels },
        padded_shape = { batch, padded_h, padded_w, channels },
        stride_h = stride_h, stride_w = stride_w, pad_h = pad_h, pad_w = pad_w,
        dilation_h = dilation_h, dilation_w = dilation_w,
    }
end

local function forward(pack, copy)
    return function(output, plan, inputs)
        if output.count == 0 then return end
        local source = inputs[1]
        if plan.pad_h > 0 or plan.pad_w > 0 then
            local padded = tensor.state(tensor.empty(plan.padded_shape, source.buffer.device, "float32"))
            memory.zero(padded.buffer.data, padded.buffer.device, padded.count * 4)
            if source.count > 0 then
                if not layout.is_contiguous(source) then
                    local packed = tensor.state(tensor.empty(source.shape, source.buffer.device, "float32"))
                    pack(packed, source)
                    source = packed
                end
                copy({ shape = source.shape, strides = padded.strides, buffer = padded.buffer, count = source.count,
                    offset = plan.pad_h * padded.strides[2] + plan.pad_w * padded.strides[3] }, source)
            end
            source = padded
        end
        local batch, row, column, channel = unpack(source.strides)
        local windows = { shape = plan.shape, count = output.count, buffer = source.buffer, offset = source.offset,
            strides = { batch, row * plan.stride_h, column * plan.stride_w,
                row * plan.dilation_h, column * plan.dilation_w, channel } }
        pack(output, windows)
    end
end

local function window_range(origin, stride, extent, windows)
    return math.max(0, math.ceil((1 - origin) / stride)),
        math.min(windows - 1, math.floor((extent - origin) / stride))
end

local function backward(gradient, node)
    local plan, input = node.plan, node.arguments[1]
    local result = tensor.full_like(input, 0)
    if result:numel() == 0 or gradient:numel() == 0 then return result end
    local _, height, width = unpack(input:shape())
    local _, out_h, out_w, kernel_h, kernel_w = unpack(plan.shape)
    for y = 1, kernel_h do
        local row = (y - 1) * plan.dilation_h + 1 - plan.pad_h
        local first_y, last_y = window_range(row, plan.stride_h, height, out_h)
        if first_y <= last_y then
            for x = 1, kernel_w do
                local column = (x - 1) * plan.dilation_w + 1 - plan.pad_w
                local first_x, last_x = window_range(column, plan.stride_w, width, out_w)
                if first_x <= last_x then
                    local target = result:slice(2, row + first_y * plan.stride_h, row + last_y * plan.stride_h, plan.stride_h)
                        :slice(3, column + first_x * plan.stride_w, column + last_x * plan.stride_w, plan.stride_w)
                    local values = gradient:select(5, x):select(4, y)
                        :slice(2, first_y + 1, last_y + 1):slice(3, first_x + 1, last_x + 1)
                    registry.add_gradient_slice(target, values)
                end
            end
        end
    end
    return result
end

registry.define{
    name = "unfold2d", arity = 1, parameters = 8, internal = true, shape = shape, backward = backward,
    forward = {
        cpu = forward(function(output, source) cpu.pack(output.buffer.data, source) end, cpu.copy),
        cuda = forward(function(output, source) cuda.forward(output, nil, { source }) end, cuda.scatter),
    },
}
