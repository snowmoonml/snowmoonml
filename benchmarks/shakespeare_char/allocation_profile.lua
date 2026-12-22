-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cuda = require("snowmoon.backend.cuda.device")
local data = require("examples.tiny_gpt.shakespeare_data")(assert(arg[1]))
local training = require("examples.tiny_gpt.shakespeare_char_training")

local requests = {}
local in_backward, backward_bytes, backward_count = false, 0, 0
local allocate = cuda.allocate
cuda.allocate = function(bytes, pointer_type)
    requests[bytes] = (requests[bytes] or 0) + 1
    if in_backward then
        backward_bytes, backward_count = backward_bytes + bytes, backward_count + 1
    end
    return allocate(bytes, pointer_type)
end

local config = { context = 256, width = 384, heads = 6, layers = 6, dropout = 0.2, seed = 1337,
    matmul_precision = "bfloat16" }
local run = training(data, config, "cuda", 64, 8)
run:validation(2)
run:update()
local function sample(phase, microbatch)
    local stats = cuda.stats()
    print(("Phase | %s | microbatch %d | live %d | reserved %d | peak live %d")
        :format(phase, microbatch, stats.allocated_bytes, stats.reserved_bytes, stats.peak_allocated_bytes))
end

local mode = arg[2]
if mode == "gradient-lifetime" or mode == "gradient-collection" or mode == "select-accumulation" or mode == "select-slice" then
    local backward, scope = run.backward, run.microbatch_scope
    local microbatch = 0
    run.microbatch_scope = function(...)
        microbatch = microbatch + 1
        local loss = scope(...)
        sample("after collection", microbatch)
        return loss
    end
    run.backward = function(loss)
        sample("end of forward", microbatch)
        in_backward = true
        backward(loss)
        in_backward = false
        sample("end of backward", microbatch)
    end
end
requests = {}
run:update()
cuda.allocate = allocate
if backward_count > 0 then
    print(("Backward | %d bytes requested | %d allocations"):format(backward_bytes, backward_count))
end

local sizes = {}
for bytes in pairs(requests) do sizes[#sizes + 1] = bytes end
table.sort(sizes)
for _, bytes in ipairs(sizes) do
    print(("Request | %d bytes | %d allocations"):format(bytes, requests[bytes]))
end

local blocks = cuda.block_stats()
sizes = {}
for bytes in pairs(blocks) do sizes[#sizes + 1] = bytes end
table.sort(sizes)
for _, bytes in ipairs(sizes) do
    local bin = blocks[bytes]
    print(("Pool | %d bytes | %d live | %d cached"):format(bytes, bin.live_blocks, bin.cached_blocks))
end
