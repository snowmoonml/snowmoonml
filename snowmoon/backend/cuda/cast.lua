local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")

return function(output, _, inputs)
    if output.count == 0 then return end
    local source = inputs[1]
    local metadata = compiler.metadata(source.shape, source.strides)
    local args = ffi.new("sm_cast[1]")
    local params = args[0]
    params.output, params.input, params.metadata = output.buffer.data, source.buffer.data, metadata
    params.count, params.rank, params.offset = output.count, #source.shape, source.offset
    params.input_bfloat16 = source.buffer.dtype == "bfloat16" and 1 or 0
    params.output_bfloat16 = output.buffer.dtype == "bfloat16" and 1 or 0
    compiler.launch("sm_cast_kernel", output.count, args, metadata)
end
