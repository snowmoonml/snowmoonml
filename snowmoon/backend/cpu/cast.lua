local dtype = require("snowmoon.core.dtype")
local elementwise = require("snowmoon.backend.cpu.elementwise")
local layout = require("snowmoon.core.layout")

return function(output, _, inputs)
    local source = inputs[1]
    local target = output.buffer
    if target.dtype == source.buffer.dtype then
        elementwise.pack(target.data, source)
        return
    end
    local encode = dtype.resolve(target.dtype).encode
    local decode = dtype.resolve(source.buffer.dtype).decode
    for index = 0, output.count - 1 do
        local offset = layout.offset(index, source.shape, source.strides, source.offset)
        target.data[index] = encode(decode(source.buffer.data[offset]))
    end
end
