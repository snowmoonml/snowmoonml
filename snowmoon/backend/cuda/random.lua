local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")

return function(output, low, high, position, normal)
    local args = ffi.new("sm_random[1]", {{
        output = output.buffer.data, count = output.count, offset = position,
        key_low = low, key_high = high,
    }})
    local name = normal and "sm_randn_kernel" or "sm_rand_kernel"
    compiler.enqueue(name, math.ceil(output.count / 4), args, output)
end
