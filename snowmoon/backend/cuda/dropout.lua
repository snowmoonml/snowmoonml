local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local layout = require("snowmoon.core.layout")

return function(output, plan, inputs)
    if output.count == 0 then return end
    local input = inputs[1]
    local args = ffi.new("sm_dropout[1]", {{
        output = output.buffer.data, input = input.buffer.data + input.offset,
        count = output.count, threshold = plan.threshold, seed = plan.seed, scale = plan.scale,
    }})
    local metadata
    if not layout.is_contiguous(input) then
        local rank = #input.shape
        args[0].rank = rank
        if rank <= 8 then
            compiler.pack_metadata(args[0].inline_metadata, input.shape, input.strides)
        else
            metadata = compiler.metadata(input.shape, input.strides)
            args[0].metadata = metadata
        end
    end
    compiler.enqueue("sm_dropout_kernel", output.count, args, output, { inputs, metadata })
end
