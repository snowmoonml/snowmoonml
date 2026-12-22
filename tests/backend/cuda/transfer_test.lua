-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local compiler = require("snowmoon.backend.cuda.compiler")
local tensor = require("snowmoon.core.tensor")

local function gpu(values, shape, dtype)
    return sm.tensor(values, shape, { device = "cuda", dtype = dtype })
end

local function copy_view(rank, dtype)
    local shape, view_shape = {}, {}
    for axis = 1, rank - 1 do shape[axis], view_shape[axis] = 1, 1 end
    shape[rank], view_shape[rank] = 6, 3
    local base = gpu({ 1, 2, 3, 4, 5, 6 }, shape, dtype)
    local even = base:slice(rank, 2, 6, 2)
    local odd = base:slice(rank, 1, 5, 2)

    local metadata, uploads = compiler.metadata, 0
    compiler.metadata = function(...)
        uploads = uploads + 1
        return metadata(...)
    end
    local ok, snapshot = pcall(function()
        local packed = even:to("cuda")
        odd:copy_(even)
        return packed
    end)
    compiler.metadata = metadata
    assert(ok, snapshot)
    assert(uploads == (rank <= 8 and 0 or 3), "unexpected view copy metadata upload count")
    assert(snapshot:dtype() == dtype and base:version() == 1)
    check.tensor(snapshot:to("cpu"), view_shape, { 2, 4, 6 })
    check.tensor(base:to("cpu"), shape, { 2, 2, 4, 4, 6, 6 })
end

copy_view(8, "float32")
copy_view(9, "bfloat16")

local overlap = gpu({ 1, 2, 3, 4, 5 })
overlap:slice(1, 2, 5):copy_(overlap:slice(1, 1, 4))
check.tensor(overlap:to("cpu"), { 5 }, { 1, 1, 2, 3, 4 })

local function address(value)
    return tostring(tensor.state(value).buffer.data)
end

local width, values = 1025, {}
for i = 1, 2 * width do values[i] = i end
local writer = gpu(values, { 2, width })
sm.memory.scope(function() end)
sm.memory.empty_cache()
local packed, old_address = sm.memory.scope(function()
    local source = gpu(values, { 2, width })
    return source:slice(2, 2, 1024, 2):to("cuda"), address(source)
end)
local replacement = writer * -1
assert(address(replacement) == old_address, "the queued copy source allocation was not reused")
assert(packed:get(1, 1) == 2 and packed:get(2, 512) == 2049)
assert(replacement:get(2, 512) == -1537)

for _, dtype in ipairs({ "float32", "bfloat16" }) do
    local sample = gpu({ 1, 2 }, nil, dtype)
    local negative_zero = -1 / math.huge
    local positive = tensor.full_like(sample, 0):to("cpu")
    local negative = tensor.full_like(sample, negative_zero):to("cpu")
    assert(1 / positive:get(1) == math.huge and 1 / negative:get(2) == -math.huge)
end

print("PASS CUDA queued view copies, aliasing, reused storage, and signed zero fills")
