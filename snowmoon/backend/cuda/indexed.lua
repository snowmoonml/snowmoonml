local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local memory = require("snowmoon.core.memory")

local indexed = {}
local status_type = { bytes = ffi.sizeof("int"), pointer = ffi.typeof("int *") }
local index_type = { bytes = ffi.sizeof("sm_index"), pointer = ffi.typeof("sm_index *") }

local function arguments(output, plan, indices, values, columns, row_stride, column_stride, ...)
    local rank = #indices.shape
    local args = ffi.new("sm_indexed[1]", {{
        output = output.buffer.data, values = values.buffer.data, indices = indices.buffer.data,
        count = indices.count * plan.width, rank = rank, width = plan.width, classes = plan.classes, columns = columns,
        index_offset = indices.offset, value_offset = values.offset,
        row_stride = row_stride, column_stride = column_stride, by_row = plan.by_row and 1 or 0,
    }})
    if rank <= 8 then
        compiler.pack_metadata(args[0].inline_metadata, indices.shape, indices.strides, ...)
        return args
    end
    local metadata = compiler.metadata(indices.shape, indices.strides, ...)
    args[0].metadata = metadata
    return args, metadata
end

function indexed.forward(output, plan, inputs)
    if output.count == 0 then return end
    local matrix, indices = inputs[1], inputs[2]
    local args, metadata = arguments(output, plan, indices, matrix, matrix.shape[2], matrix.strides[1], matrix.strides[2])
    local host = ffi.new("int[1]")
    local invalid = memory.allocate(1, status_type, "cuda")
    memory.zero(invalid, "cuda", status_type.bytes)
    args[0].invalid = invalid
    compiler.enqueue("sm_indexed_read_kernel", output.count, args, output, { inputs, metadata })
    -- The status read waits for the kernel on the default stream.
    memory.copy(host, "cpu", invalid, "cuda", status_type.bytes)
    assert(host[0] == 0, plan.label .. " class out of range")
end

function indexed.backward(output, plan, indices, gradient)
    if output.count == 0 then return end
    if indices.count == 0 then
        memory.zero(output.buffer.data, "cuda", output.count * ffi.sizeof("float"))
        return
    end
    local channel_stride = plan.by_row and 0 or gradient.strides[#gradient.shape]
    local args, metadata = arguments(output, plan, indices, gradient, output.shape[2], 0, channel_stride, gradient.strides)
    if plan.by_row then
        memory.zero(output.buffer.data, "cuda", output.count * ffi.sizeof("float"))
        return compiler.enqueue("sm_indexed_add_kernel", indices.count, args, output, { indices, gradient, metadata })
    end

    -- Small batches can share a row's token offsets within one block.
    if indices.count <= 128 and plan.classes <= 128 and output.count * indices.count <= 2^20 then
        return compiler.enqueue("sm_embedding_small_gradient_kernel", plan.classes * 128, args, output,
            { indices, gradient, metadata })
    end
    local heads = memory.allocate(plan.classes, index_type, "cuda")
    local links = memory.allocate(indices.count, index_type, "cuda")
    local keepalive = { indices, gradient, metadata, heads, links }
    args[0].heads, args[0].links = heads, links
    memory.zero(heads, "cuda", plan.classes * index_type.bytes)
    compiler.enqueue("sm_embedding_group_kernel", indices.count, args, output, keepalive)
    compiler.enqueue("sm_embedding_order_kernel", plan.classes, args, output, keepalive)
    compiler.enqueue("sm_embedding_gradient_kernel", output.count, args, output, keepalive)
end

return indexed
