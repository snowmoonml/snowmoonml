local capture = require("snowmoon.core.capture")
local layout = require("snowmoon.core.layout")
local op = require("snowmoon.ops.registry").call
local tensor = require("snowmoon.core.tensor")

-- Flatten positions into rows so embedding lookup uses a single matrix multiply.
return function(indices, classes, label)
    capture.require_eager("reading class indices")
    local source = assert(tensor.state(indices), label .. " expects a tensor of class indices")
    assert(source.buffer.dtype == "float32", label .. " expects float32 class indices")
    local host = source.buffer.device == "cpu" and source or tensor.state(indices:to("cpu"))
    for index = 0, host.count - 1 do
        local offset = layout.offset(index, host.shape, host.strides, host.offset)
        local value = host.buffer.data[offset]
        assert(value >= 1 and value <= classes and value % 1 == 0, label .. " class out of range")
    end

    local values = {}
    for class = 1, classes do
        values[class] = class
    end
    local columns = tensor.new(values, nil, { device = source.buffer.device, dtype = source.buffer.dtype })
    local contiguous = layout.is_contiguous(source) and indices or indices:to(source.buffer.device)
    return op("eq", contiguous:reshape({ source.count, 1 }), columns)
end
