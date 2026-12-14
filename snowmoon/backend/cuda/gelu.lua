local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")

local function launch(name, output, input, gradient)
    local args = ffi.new("sm_gelu[1]", {{
        output = output.buffer.data,
        input = input.buffer.data + input.offset,
        gradient = gradient and gradient.buffer.data + gradient.offset or nil,
        count = output.count,
    }})
    compiler.enqueue(name, output.count, args, output, { input, gradient })
end

return {
    forward = function(output, _, inputs) launch("sm_gelu_forward", output, inputs[1]) end,
    backward = function(output, input, gradient) launch("sm_gelu_backward", output, input, gradient) end,
}
