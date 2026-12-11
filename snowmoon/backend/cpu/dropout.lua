local bit = require("bit")
local layout = require("snowmoon.core.layout")

local function sample(index, seed)
    local value = bit.tobit(index + seed)
    value = bit.tobit(bit.bxor(value, bit.rshift(value, 16)) * 0x9e37)
    value = bit.tobit(bit.bxor(value, bit.rshift(value, 15)) * 0x85eb)
    return bit.bxor(value, bit.rshift(value, 16)) % 2^32
end

return function(output, plan, inputs)
    local input = inputs[1]
    local contiguous = layout.is_contiguous(input)
    for index = 0, output.count - 1 do
        local offset = contiguous and input.offset + index or layout.offset(index, input.shape, input.strides, input.offset)
        output.buffer.data[index] = sample(index, plan.seed) < plan.threshold and 0
            or input.buffer.data[offset] * plan.scale
    end
end
