local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local dtype = require("snowmoon.core.dtype")

local cast = {}

local function copy(output, source, view, scatter)
    if source.count == 0 then return end
    local rank = #view.shape
    local args = ffi.new("sm_copy[1]", {{
        output = output.buffer.data + output.offset,
        input = source.buffer.data + source.offset,
        count = source.count, rank = rank,
        input_bfloat16 = source.buffer.dtype == "bfloat16" and 1 or 0,
        output_bfloat16 = output.buffer.dtype == "bfloat16" and 1 or 0,
        raw_bytes = dtype.is_integer(source.buffer.dtype) and dtype.resolve(source.buffer.dtype).bytes or 0,
        scatter = scatter,
    }})
    local metadata
    if rank <= 8 then
        compiler.pack_metadata(args[0].inline_metadata, view.shape, view.strides)
    else
        metadata = compiler.metadata(view.shape, view.strides)
        args[0].metadata = metadata
    end
    compiler.enqueue("sm_copy_kernel", source.count, args, output, { source, metadata })
end

function cast.forward(output, _, inputs)
    local source = inputs[1]
    copy(output, source, source, 0)
end

function cast.scatter(destination, source)
    copy(destination, source, destination, 1)
end

return cast
