local bit = require("bit")
local prng = require("snowmoon.core.prng")

local unit = 2^-24
local circle = 2 * math.pi

local function normal_pair(first, second)
    local radius = math.sqrt(-2 * math.log((first + 1) * unit))
    local angle = circle * second * unit
    return radius * math.cos(angle), radius * math.sin(angle)
end

return function(output, low, high, position, normal)
    local data = output.buffer.data
    for item = 0, output.count - 1, 4 do
        local counter = position + item / 4
        local a, b, c, d = prng.block(tonumber(counter % 4294967296ULL), tonumber(counter / 4294967296ULL),
            0, 0, low, high)
        a, b, c, d = bit.rshift(a, 8), bit.rshift(b, 8), bit.rshift(c, 8), bit.rshift(d, 8)
        if normal then
            a, b = normal_pair(a, b)
            c, d = normal_pair(c, d)
        else
            a, b, c, d = a * unit, b * unit, c * unit, d * unit
        end
        data[item] = a
        if item + 1 < output.count then data[item + 1] = b end
        if item + 2 < output.count then data[item + 2] = c end
        if item + 3 < output.count then data[item + 3] = d end
    end
end
