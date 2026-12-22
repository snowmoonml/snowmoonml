-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local dtype = require("snowmoon.core.dtype")
local memory = require("snowmoon.core.memory")

local index = { bytes = ffi.sizeof("sm_index"), pointer = ffi.typeof("sm_index *") }
local max_tile = 128

return function(output, plan, inputs)
    if output.count == 0 then return end
    local input = inputs[1]
    local tile = 1
    while tile < plan.width and tile < max_tile do tile = tile * 2 end

    local args = ffi.new("sm_order[1]", {{
        input = input.buffer.data + input.offset, output = output.buffer.data,
        rows = plan.rows, width = plan.width, rank = #plan.outer_shape,
        input_stride = plan.input_stride, output_stride = plan.output_stride, selected = plan.selected,
        tile_width = tile, input_type = dtype.resolve(input.buffer.dtype).copy_code,
        index64 = plan.dtype == "int64" and 1 or 0, descending = plan.descending and 1 or 0,
    }})
    local owners = { input }
    if #plan.outer_shape <= 8 then
        compiler.pack_metadata(args[0].inline_metadata, plan.outer_shape, plan.outer_strides)
    else
        local metadata = compiler.metadata(plan.outer_shape, plan.outer_strides)
        args[0].metadata = metadata
        owners[#owners + 1] = metadata
    end

    local first, second
    if tile < plan.width then
        first = memory.allocate(input.count, index, "cuda")
        owners[#owners + 1] = first
        args[0].scratch = first
        if tile * 2 < plan.width then
            second = memory.allocate(input.count, index, "cuda")
            owners[#owners + 1] = second
        end
    end
    local tiles = plan.rows * math.ceil(plan.width / tile)
    compiler.enqueue("sm_order_tiles", tiles * compiler.block_threads, args, output, owners)

    local run = tile
    while run < plan.width do
        args[0].previous, args[0].run_width = first, run
        args[0].scratch = run * 2 < plan.width and second or nil
        compiler.enqueue("sm_order_merge", input.count, args, output, owners)
        first, second, run = second, first, run * 2
    end
end
