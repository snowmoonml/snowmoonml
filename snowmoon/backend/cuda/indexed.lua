local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local memory = require("snowmoon.core.memory")
local runtime = require("snowmoon.backend.cuda.runtime")

local indexed = {}
local status_type = { bytes = ffi.sizeof("int"), pointer = ffi.typeof("int *") }
local index_type = { bytes = ffi.sizeof("sm_index"), pointer = ffi.typeof("sm_index *") }

local function arguments(output, plan, indices, values, columns, row_stride, column_stride, metadata)
    return ffi.new("sm_indexed[1]", {{
        output.buffer.data, values.buffer.data, indices.buffer.data, metadata,
        indices.count * plan.width, #indices.shape, plan.width, plan.classes, columns,
        indices.offset, values.offset, row_stride, column_stride, plan.by_row and 1 or 0,
    }})
end

function indexed.forward(output, plan, inputs)
    if output.count == 0 then return end
    local matrix, indices = inputs[1], inputs[2]
    local metadata = compiler.metadata(indices.shape, indices.strides)
    local args = arguments(output, plan, indices, matrix, matrix.shape[2], matrix.strides[1], matrix.strides[2], metadata)
    local host = ffi.new("int[1]")
    local invalid = memory.allocate(1, status_type, "cuda")
    memory.copy(invalid, "cuda", host, "cpu", status_type.bytes)
    args[0].invalid = invalid
    compiler.launch("sm_indexed_read_kernel", output.count, args, metadata)
    memory.copy(host, "cpu", invalid, "cuda", status_type.bytes)
    assert(host[0] == 0, plan.label .. " class out of range")
end

function indexed.backward(output, plan, indices, gradient)
    if output.count == 0 then return end
    local api = runtime.load()
    local metadata = compiler.metadata(indices.shape, indices.strides, gradient.strides)
    local channel_stride = plan.by_row and 0 or gradient.strides[#gradient.shape]
    local args = arguments(output, plan, indices, gradient, output.shape[2], 0, channel_stride, metadata)
    if plan.by_row or indices.count == 0 then
        api.check(api.cudart.cudaMemset(output.buffer.data, 0, output.count * ffi.sizeof("float")), "zero indexed gradient")
        if indices.count == 0 then
            api.check(api.cudart.cudaDeviceSynchronize(), "zero indexed gradient")
        else
            compiler.launch("sm_indexed_add_kernel", indices.count, args, metadata)
        end
        return
    end

    -- A short scan avoids allocating and launching the grouping kernels on small batches.
    if indices.count <= 128 and plan.classes <= 128 and output.count * indices.count <= 2^20 then
        compiler.launch("sm_embedding_small_gradient_kernel", output.count, args, metadata)
        return
    end
    local heads = memory.allocate(plan.classes, index_type, "cuda")
    local links = memory.allocate(indices.count, index_type, "cuda")
    local keepalive = { metadata, heads, links }
    args[0].heads, args[0].links = heads, links
    api.check(api.cudart.cudaMemset(heads, 0, plan.classes * index_type.bytes), "zero embedding groups")
    compiler.launch("sm_embedding_group_kernel", indices.count, args, keepalive)
    compiler.launch("sm_embedding_order_kernel", plan.classes, args, keepalive)
    compiler.launch("sm_embedding_gradient_kernel", output.count, args, keepalive)
end

return indexed
