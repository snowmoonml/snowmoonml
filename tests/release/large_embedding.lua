-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local device = arg[1] or "cpu"
assert(device == "cpu" or device == "cuda", "expected cpu or cuda")

ffi.cdef[[
    struct snowmoon_release_timespec { long seconds, nanoseconds; };
    int clock_gettime(int clock, struct snowmoon_release_timespec *time);
]]
local clock = ffi.new("struct snowmoon_release_timespec[1]")
local monotonic = assert(({ Linux = 1, OSX = 6 })[ffi.os], "expected Linux or macOS")
local function milliseconds()
    assert(ffi.C.clock_gettime(monotonic, clock) == 0)
    return tonumber(clock[0].seconds) * 1000 + tonumber(clock[0].nanoseconds) / 1e6
end

local vocabulary, positions, width = 32768, 4096, 64
local layer = sm.nn.Embedding(vocabulary, width, 1729, device)
local ids, occurrences = {}, {}
for i = 1, positions do
    local id = i <= 2 and vocabulary or ((i - 1) * 8191) % (vocabulary / 16) + 1
    ids[i] = id
    occurrences[id] = (occurrences[id] or 0) + 1
end
local indices = sm.indices(ids, { positions }, { device = device })
local function lookup() return layer(indices) end

sm.memory.scope(function() end)
local before = device == "cuda" and sm.memory.stats()
local output = sm.no_grad(lookup)
assert(output:numel() == positions * width, "unexpected embedding result size")
local memory = ""
if before then
    local extra_bytes = sm.memory.stats().peak_allocated_bytes - before.allocated_bytes
    local expected_output_bytes = positions * width * 4
    assert(extra_bytes <= expected_output_bytes + 8192, "indexed read exceeded its output and scratch budget")
    memory = (" | peak extra %d bytes | dense mask equivalent %d bytes")
        :format(extra_bytes, vocabulary * positions * 4)
end
for _, position in ipairs({ 1, 2, 3, positions }) do
    for _, channel in ipairs({ 1, width }) do
        assert(output:get(position, channel) == layer.weight:get(ids[position], channel))
    end
end
output = nil

local elapsed = {}
for sample = 1, 7 do
    sm.memory.scope(function() end)
    local start = milliseconds()
    sm.no_grad(function()
        for _ = 1, 15 do lookup() end
    end)
    elapsed[sample] = (milliseconds() - start) / 15
end
table.sort(elapsed)
local objective = layer(indices):sum()
objective:backward()
assert(layer.weight.grad:get(vocabulary, 1) == 2 and layer.weight.grad:get(vocabulary, width) == 2)
assert(layer.weight.grad:get(ids[3], 1) == occurrences[ids[3]])
assert(layer.weight.grad:get(vocabulary - 1, width) == 0)
print(("PASS large %s lookup | vocabulary %d | positions %d | width %d | median %.4f ms%s")
    :format(device, vocabulary, positions, width, elapsed[4], memory))
