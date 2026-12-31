-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local dtype = require("snowmoon.core.dtype")
local index_check = require("snowmoon.backend.cuda.index_check")
local layout = require("snowmoon.core.layout")

local cast = {}
-- On the measured CUDA workload the vector launch pays off for large casts.
local vector_min_count = 1024 * 1024

local function vector_rows(view)
    local last = #view.shape
    if last == 0 or view.shape[last] % 4 ~= 0 or view.strides[last] ~= 1 then return false end
    for axis = 1, last - 1 do
        if view.shape[axis] > 1 and view.strides[axis] % 4 ~= 0 then return false end
    end
    return true
end

local function copy(output, source, view, scatter, invalid)
    if source.count == 0 then return end
    local rank = #view.shape
    local args = ffi.new("sm_copy[1]", {{
        output = output.buffer.data + output.offset,
        input = source.buffer.data + source.offset,
        count = source.count, rank = rank,
        source_type = dtype.resolve(source.buffer.dtype).copy_code,
        target_type = dtype.resolve(output.buffer.dtype).copy_code,
        scatter = scatter, invalid = invalid,
    }})
    local source_type, target_type = source.buffer.dtype, output.buffer.dtype
    local narrow = source_type == "float32" and target_type == "bfloat16"
    local widen = source_type == "bfloat16" and target_type == "float32"
    local kernel, launch_count = "sm_copy_kernel", source.count
    if scatter == 0 and source.count >= vector_min_count and (narrow or widen) then
        local input_bytes, output_bytes = narrow and 16 or 8, narrow and 8 or 16
        if ffi.cast("uintptr_t", args[0].input) % input_bytes == 0
            and ffi.cast("uintptr_t", args[0].output) % output_bytes == 0 then
            local contiguous = layout.is_contiguous(source)
            if contiguous or vector_rows(source) then
                kernel = narrow and "sm_copy_float32_to_bfloat16" or "sm_copy_bfloat16_to_float32"
                launch_count = math.ceil(source.count / 4)
                if contiguous then
                    rank = 0
                else
                    kernel = kernel .. "_strided"
                end
            end
        end
    end
    local metadata
    if rank > 0 and rank <= 8 then
        compiler.pack_metadata(args[0].inline_metadata, view.shape, view.strides)
    elseif rank > 8 then
        metadata = compiler.metadata(view.shape, view.strides)
        args[0].metadata = metadata
    end
    compiler.enqueue(kernel, launch_count, args, output, { source, metadata, invalid })
end

function cast.forward(output, _, inputs)
    local source = inputs[1]
    local source_type = dtype.resolve(source.buffer.dtype)
    local target_type = dtype.resolve(output.buffer.dtype)
    local checked = (target_type.name == "int32" or target_type.name == "int64")
        and source_type.name ~= target_type.name and source_type.name ~= "bool"
        and not dtype.can_cast_safely(source_type.name, target_type.name)
    local invalid
    if checked and output.count > 0 then invalid = index_check.allocate_status() end
    copy(output, source, source, 0, invalid)
    if checked then index_check.verify(invalid, "cast", "cast value out of range for " .. target_type.name) end
end

function cast.scatter(destination, source)
    copy(destination, source, destination, 1, nil)
end

return cast
