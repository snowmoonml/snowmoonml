-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local dtype = require("snowmoon.core.dtype")
local index_check = require("snowmoon.backend.cuda.index_check")
local memory = require("snowmoon.core.memory")
local precision = require("snowmoon.core.precision")
local transfer = require("snowmoon.backend.cuda.transfer")

local indexed = {}
local index_type = { bytes = ffi.sizeof("sm_index"), pointer = ffi.typeof("sm_index *") }
local word = { bytes = ffi.sizeof("unsigned int"), pointer = ffi.typeof("unsigned int *") }

local function arguments(output, plan, indices, values, columns, row_stride, column_stride, ...)
    local rank = #indices.shape
    local args = ffi.new("sm_indexed[1]", {{
        output = output.buffer.data, values = values.buffer.data, indices = indices.buffer.data,
        count = indices.count * plan.width, rank = rank, width = plan.width, classes = plan.classes, columns = columns,
        index_offset = indices.offset, value_offset = values.offset,
        row_stride = row_stride, column_stride = column_stride, by_row = plan.by_row and 1 or 0,
        zero_padding = plan.zero_padding and 1 or 0, index64 = indices.buffer.dtype == "int64" and 1 or 0,
        float64 = output.buffer.dtype == "float64" and 1 or 0,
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
    local invalid = index_check.status(indices, plan.classes, plan.zero_padding)
    args[0].invalid = invalid
    compiler.enqueue("sm_indexed_read_kernel", output.count, args, output, { inputs, metadata })
    index_check.verify(invalid, plan.label)
end

function indexed.backward(output, plan, indices, gradient, token_bags, token_scales)
    if output.count == 0 then return end
    local element_bytes = output.buffer.dtype == "float64" and ffi.sizeof("double") or ffi.sizeof("float")
    if indices.count == 0 then
        memory.zero(output.buffer.data, "cuda", output.count * element_bytes)
        return
    end
    local channel_stride = plan.by_row and 0 or gradient.strides[#gradient.shape]
    local args, metadata = arguments(output, plan, indices, gradient, output.shape[2],
        token_bags and gradient.strides[1] or 0, channel_stride, gradient.strides)
    args[0].token_bags, args[0].token_scales = token_bags, token_scales
    if plan.by_row then
        memory.zero(output.buffer.data, "cuda", output.count * element_bytes)
        return compiler.enqueue("sm_indexed_add_kernel", indices.count, args, output, { indices, gradient, metadata })
    end

    -- Small batches can share a row's token offsets within one block.
    if indices.count <= 128 and plan.classes <= 128 and output.count * indices.count <= 2^20 then
        return compiler.enqueue("sm_embedding_small_gradient_kernel", plan.classes * 128, args, output,
            { indices, gradient, metadata, token_bags, token_scales })
    end
    local heads = memory.allocate(plan.classes, index_type, "cuda")
    local links = memory.allocate(indices.count, index_type, "cuda")
    local keepalive = { indices, gradient, metadata, heads, links, token_bags, token_scales }
    args[0].heads, args[0].links = heads, links
    memory.zero(heads, "cuda", plan.classes * index_type.bytes)
    compiler.enqueue("sm_embedding_group_kernel", indices.count, args, output, keepalive)
    compiler.enqueue("sm_embedding_order_kernel", plan.classes, args, output, keepalive)
    compiler.enqueue("sm_embedding_gradient_kernel", output.count, args, output, keepalive)
end

local function axis_arguments(output, plan, indices, values, status, written)
    local rank = #indices.shape
    local args = ffi.new("sm_axis_index[1]", {{
        output = output.buffer.data, values = values.buffer.data + values.offset,
        indices = indices.buffer.data + indices.offset,
        count = indices.count, rank = rank, extent = plan.extent, axis_stride = plan.axis_stride,
        index64 = indices.buffer.dtype == "int64" and 1 or 0,
        value_bytes = values.buffer.dtype == "float32" and 0 or dtype.resolve(values.buffer.dtype).bytes,
        status = status, written = written,
    }})
    local metadata
    if rank <= 8 then
        compiler.pack_metadata(args[0].inline_metadata, indices.shape, indices.strides,
            plan.outer_strides, values.strides)
    else
        metadata = compiler.metadata(indices.shape, indices.strides, plan.outer_strides, values.strides)
        args[0].metadata = metadata
    end
    return args, { indices, values, metadata, status, written }
end

local function launch_axis(name, output, plan, indices, values, status, written)
    local args, owners = axis_arguments(output, plan, indices, values, status, written)
    compiler.enqueue(name, indices.count, args, output, owners)
end

local function add(output, plan, indices, values, status)
    if not precision.is_deterministic() then
        return launch_axis("sm_scatter_add_kernel", output, plan, indices, values, status)
    end
    local args, owners = axis_arguments(output, plan, indices, values, status)
    local heads = memory.allocate(output.count, index_type, "cuda")
    local links = memory.allocate(indices.count, index_type, "cuda")
    args[0].heads, args[0].links, args[0].output_count = heads, links, output.count
    local keepalive = { owners, heads, links }
    memory.zero(heads, "cuda", output.count * index_type.bytes)
    compiler.enqueue("sm_scatter_group_kernel", indices.count, args, output, keepalive)
    compiler.enqueue("sm_scatter_ordered_add_kernel", output.count, args, output, keepalive)
end

function indexed.gather(output, plan, inputs)
    if output.count == 0 then return end
    local indices = inputs[2]
    local status = index_check.status(indices, plan.extent, false)
    launch_axis("sm_gather_kernel", output, plan, indices, inputs[1], status)
    index_check.verify(status, "gather", plan.error)
end

function indexed.gather_backward(output, plan, indices, gradient)
    if indices.count == 0 then return end
    add(output, plan, indices, gradient)
end

function indexed.scatter(output, plan, inputs, trusted)
    transfer(output, nil, inputs)
    local indices, updates = inputs[2], inputs[3]
    if indices.count == 0 then return end

    local status, written
    if not trusted then
        if plan.add then
            status = index_check.status(indices, plan.extent, false)
        else
            -- One bit per destination identifies duplicate writers before any write races.
            status = index_check.allocate_status()
            local words = math.ceil(output.count / 32)
            written = memory.allocate(words, word, "cuda")
            memory.zero(written, "cuda", words * word.bytes)
        end
    end
    if plan.add then
        add(output, plan, indices, updates, status)
    else
        launch_axis("sm_scatter_kernel", output, plan, indices, updates, status, written)
    end
    local code = index_check.read(status)
    assert(code % 2 == 0, plan.error)
    assert(code == 0, "scatter has duplicate destinations")
end

return indexed
