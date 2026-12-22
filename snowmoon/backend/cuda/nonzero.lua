-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.cuda.compiler")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")

local nonzero = {}
local pointer = ffi.typeof("sm_index *")
local index = { bytes = ffi.sizeof("sm_index"), pointer = pointer }
local threads = compiler.block_threads

local function scan_offsets(counts, count, total, owners)
    local levels = {}
    while true do
        local tiles = math.ceil(count / threads)
        local sums = tiles == 1 and total or memory.allocate(tiles, index, "cuda")
        owners[#owners + 1] = sums
        local args = ffi.new("sm_nonzero_scan[1]", {{
            values = counts, sums = sums, count = count, tiles = tiles,
        }})
        compiler.enqueue("sm_nonzero_scan_tiles", tiles * threads, args, counts, owners)
        if tiles == 1 then break end
        levels[#levels + 1] = args
        counts, count = sums, tiles
    end
    for i = #levels, 1, -1 do
        local args = levels[i]
        compiler.enqueue("sm_nonzero_add_tile_offsets", tonumber(args[0].count), args, args[0].values, owners)
    end
end

local function select_tiles(input, total)
    local tiles = math.ceil(input.count / threads)
    local counts = memory.allocate(tiles, index, "cuda")
    local args = ffi.new("sm_nonzero[1]", {{
        input = input.buffer.data + input.offset,
        count = input.count, tiles = tiles, rank = #input.shape,
        input_type = dtype.resolve(input.buffer.dtype).copy_code,
        contiguous = layout.is_contiguous(input) and 1 or 0,
        counts = counts, offsets = counts,
    }})
    local owners = { input, counts, total }
    if #input.shape <= 16 then
        compiler.pack_metadata(args[0].inline_metadata, input.shape, input.strides)
    else
        local metadata = compiler.metadata(input.shape, input.strides)
        args[0].metadata = metadata
        owners[#owners + 1] = metadata
    end
    compiler.enqueue("sm_nonzero_count", tiles * threads, args, counts, owners)
    scan_offsets(counts, tiles, total, owners)
    return { args = args, owners = owners, tiles = tiles }
end

local function write_coordinates(pass, output, data, capacity)
    local args = pass.args
    args[0].output, args[0].capacity = data, capacity
    compiler.enqueue("sm_nonzero_write", pass.tiles * threads, args, output, pass.owners)
end

function nonzero.count(input)
    if input.count == 0 then return 0 end
    local total = memory.allocate(1, index, "cuda")
    local pass = select_tiles(input, total)
    local host = ffi.new("sm_index[1]")
    memory.copy(host, "cpu", total, "cuda", index.bytes)
    return tonumber(host[0]), pass
end

function nonzero.write(output, _, pass)
    if output.count > 0 then
        write_coordinates(pass, output, ffi.cast(pointer, output.buffer.data), output.shape[1])
    end
end

function nonzero.fixed(output, plan, inputs)
    local input = inputs[1]
    local total = ffi.cast(pointer, output.buffer.data)
    if input.count == 0 then
        memory.zero(total, "cuda", output.count * index.bytes)
        return
    end
    local pass = select_tiles(input, total)
    if output.count == 1 then return end
    write_coordinates(pass, output, total + 1, plan.capacity)
    local padding = ffi.new("sm_nonzero_padding[1]", {{
        output = total + 1, total = total, capacity = plan.capacity, rank = #input.shape,
    }})
    compiler.enqueue("sm_nonzero_pad", output.count - 1, padding, output, pass.owners)
end

return nonzero
