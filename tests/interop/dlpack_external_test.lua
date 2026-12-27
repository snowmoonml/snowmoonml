-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
assert(#arg == 1, "usage: dlpack_external_test.lua LIBTORCH_BRIDGE")
ffi.cdef[[
const char *dlpack_torch_version(void);
int dlpack_torch_producer_releases(void);
void *dlpack_torch_producer(bool legacy);
void *dlpack_torch_child(void *pointer, bool legacy, bool contiguous);
bool dlpack_torch_child_check(void *child, double first, double second, bool write);
void dlpack_torch_child_release(void *child);
void dlpack_torch_release_copies(void **children, int count);
]]
local torch = ffi.load(arg[1])
local precise = 3 + 2^-40
local function source()
    local base = sm.tensor({ 1, precise, precise, 4, 5, 6 }, { 2, 3 }, { dtype = "float64" })
    return base, base:transpose(1, 2)
end
local function adopt(value, legacy, copy)
    local child = torch.dlpack_torch_child(sm.to_dlpack(value, { copy = copy, legacy = legacy }):take(),
        legacy, copy)
    assert(child ~= nil, "LibTorch rejected the DLPack dtype, shape, or strides")
    return ffi.gc(child, torch.dlpack_torch_child_release)
end

local function import_child(legacy)
    local foreign = sm.from_dlpack(torch.dlpack_torch_producer(legacy), { legacy = legacy, copy = false })
    return foreign:select(1, 2)
end

for _, legacy in ipairs({ true, false }) do
    local prior_releases = torch.dlpack_torch_producer_releases()
    sm.memory.scope(function()
        local kept = import_child(legacy)
        sm.memory.scope(function() end)
        assert(torch.dlpack_torch_producer_releases() == prior_releases
            and kept:get(1) == 3 and kept:get(2) == 6, "Snowmoon child lost independent producer storage")
    end)
    assert(torch.dlpack_torch_producer_releases() == prior_releases + 1, "producer release was not exactly once")
    sm.memory.scope(function() end)
    local baseline = sm.memory.stats("cpu").allocated_bytes

    local alias, copy = sm.memory.scope(function()
        local base, view = source()
        local copy = adopt(view:slice(1, 2, 3), legacy, true)
        local alias = adopt(view:slice(1, 1, 2), legacy, false)
        base:set_(8, 2, 3)
        base:set_(9, 2, 2)
        assert(torch.dlpack_torch_child_check(copy, precise, 6, true), "export snapshot changed with its source")
        assert(base:get(2, 3) == 8, "copied export wrote into the original")
        assert(torch.dlpack_torch_child_check(alias, precise, 9, true), "zero-copy export is not a live strided view")
        assert(base:get(2, 2) == -7, "writable foreign alias lost its backing storage")
        return alias, copy
    end)
    sm.memory.scope(function() end)
    assert(sm.memory.stats("cpu").allocated_bytes == baseline + 48, "zero-copy child did not retain just the base")
    assert(torch.dlpack_torch_child_check(alias, precise, -7, false), "foreign child lost its Snowmoon owner")
    torch.dlpack_torch_child_release(ffi.gc(alias, nil))
    torch.dlpack_torch_child_release(ffi.gc(copy, nil))
    sm.memory.scope(function() end)
    assert(sm.memory.stats("cpu").allocated_bytes == baseline, "zero-copy child release retained CPU storage")
end

-- The copied export uses a native finalizer and can be destroyed off the Lua thread.
-- Zero-copy exports use a Lua callback and are released on this thread above.
local count = 1024
local copies = ffi.new("void *[?]", count)
for index = 0, count - 1 do
    local _, view = source()
    local child = adopt(view:slice(1, 2, 3), index % 2 == 0, true)
    copies[index] = ffi.gc(child, nil)
end
sm.memory.scope(function() end)
for index = 0, count - 1 do
    assert(torch.dlpack_torch_child_check(copies[index], precise, 6, false), "foreign copy outlived its data")
end
torch.dlpack_torch_release_copies(copies, count)
print(("PASS external LibTorch %s DLPack | two ABIs | exact FP64 strided child | %d copied releases on four foreign workers")
    :format(ffi.string(torch.dlpack_torch_version()), count))
