-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local tensor = require("snowmoon.core.tensor")
local check = require("tests.check")
local device = arg[1] or "cpu"

local input = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 }, { device = device })
local view = input:transpose(1, 2):slice(1, 2, 3)
local wide = sm.tensor({ 1 + 2^-40 }, { 1 }, { device = device, dtype = "float64" })
local restored = sm.from_dlpack(sm.to_dlpack(wide), { device = device })
assert(restored:dtype() == "float64" and restored:get(1) == 1 + 2^-40)
local half = sm.tensor({ 2^-24 }, { 1 }, { device = device, dtype = "float16" })
local imported_half = sm.from_dlpack(sm.to_dlpack(half), { device = device })
assert(imported_half:dtype() == "float16" and imported_half:get(1) == 2^-24)

local exported = sm.to_dlpack(view)
input:set_(99, 1, 2)
local copied = sm.from_dlpack(exported, { device = device })
check.tensor(copied, { 2, 2 }, { 2, 5, 3, 6 })
assert(copied:device() == device and not copied:requires_grad())
check.fails("live DLPack handle", function() sm.from_dlpack(exported) end)
check.fails("already consumed or closed", function() exported:take() end)
exported:close()

local options = { device = device, dtype = "bfloat16" }
local scalar = sm.tensor({ 1.5 }, {}, options)
local legacy = sm.to_dlpack(scalar, { legacy = true }):take()
assert(legacy.dl_tensor.ndim == 0 and legacy.dl_tensor.device.device_type == 1 and legacy.dl_tensor.dtype.code == 4)
check.fails("pointer ABI", function() sm.from_dlpack(legacy, { legacy = false }) end)
check.tensor(sm.from_dlpack(legacy), {}, { 1.5 })
local empty = sm.to_dlpack(sm.zeros({ 3, 0 }, { device = device, dtype = "bool" })):take()
assert(empty.version.major == 1 and empty.flags == 2ULL and empty.dl_tensor.data == nil)
local copied_empty = sm.from_dlpack(empty)
assert(copied_empty:dtype() == "bool" and copied_empty:numel() == 0 and copied_empty:shape()[1] == 3)

local function foreign()
    local data = ffi.new("float[7]", { -99, 1, 2, 3, 4, 5, 6 })
    local shape, strides = ffi.new("int64_t[2]", { 3, 2 }), ffi.new("int64_t[2]", { 1, 3 })
    local calls = 0
    local release = ffi.cast("void (*)(sm_dlpack_versioned *)", function() calls = calls + 1 end)
    local pointer = ffi.new("sm_dlpack_versioned[1]")
    pointer[0].version.major, pointer[0].flags, pointer[0].deleter = 1, 1, release
    local dl = pointer[0].dl_tensor
    dl.data, dl.ndim, dl.shape, dl.strides, dl.byte_offset = data, 2, shape, strides, 4
    dl.device.device_type, dl.dtype.code, dl.dtype.bits, dl.dtype.lanes = 1, 2, 32, 1
    return ffi.cast("sm_dlpack_versioned *", pointer), function() return calls end, release, { data, shape, strides, pointer }
end

local pointer, calls, callback, keep = foreign()
local function borrow()
    local alias = sm.from_dlpack(pointer, { copy = false })
    assert(tensor.state(alias).buffer.data == ffi.cast("float *", keep[1]) + 1)
    check.tensor(alias, { 3, 2 }, { 1, 4, 2, 5, 3, 6 })
    check.fails("read-only tensor storage", function() alias:set_(9, 1, 1) end)
    check.fails("read-only tensor storage", function() alias:mul_(2) end)
    return alias:transpose(1, 2):slice(2, 1, 2)
end
local retained = borrow()
sm.memory.scope(function() end)
assert(calls() == 0, "DLPack owner died while a view was still live")
check.tensor(retained, { 2, 2 }, { 1, 2, 4, 5 })
retained = nil
-- LuaJIT traces may retain temporary view roots captured while checking the alias.
jit.flush()
for _ = 1, 3 do collectgarbage("collect") end
assert(calls() == 1, "DLPack owner must release exactly once")
callback:free()

pointer, calls, callback, keep = foreign()
pointer[0].version.major = 2
check.fails("unsupported DLPack major", function() sm.from_dlpack(pointer) end)
pointer[0].version.major = 1
keep[3][0] = -1
check.fails("nonnegative strides", function() sm.from_dlpack(pointer) end)
keep[3][0] = 1
assert(calls() == 0, "a rejected import consumed the foreign tensor")
local writable = sm.from_dlpack(pointer, { device = device })
assert(calls() == 1, "copied import did not release the producer")
check.tensor(writable, { 3, 2 }, { 1, 4, 2, 5, 3, 6 })
writable:set_(8, 1, 1)
assert(writable:get(1, 1) == 8 and keep[1][1] == 1)
callback:free()

do
    local pointer_w, calls_w, callback_w, keep_w = foreign()
    pointer_w[0].flags = 0
    local writable = sm.from_dlpack(pointer_w, { copy = false })
    assert(not tensor.state(writable).buffer.readonly)
    writable:set_(9, 1, 1)
    assert(keep_w[1][1] == 9)
    writable = nil
    jit.flush()
    for _ = 1, 3 do collectgarbage("collect") end
    assert(calls_w() == 1)
    callback_w:free()

    local pointer_bad, calls_bad, callback_bad, keep_bad = foreign()
    pointer_bad[0].flags = 4
    check.fails("sub-byte padded", function() sm.from_dlpack(pointer_bad, { copy = false }) end)
    pointer_bad[0].flags = 8
    check.fails("unsupported DLPack tensor flags", function() sm.from_dlpack(pointer_bad) end)
    assert(calls_bad() == 0)
    pointer_bad[0].flags = 2
    local copied_flag = sm.from_dlpack(pointer_bad, { copy = false })
    assert(not tensor.state(copied_flag).buffer.readonly)
    copied_flag = nil
    jit.flush()
    for _ = 1, 3 do collectgarbage("collect") end
    assert(calls_bad() == 1)
    callback_bad:free()

    local pointer_ro, calls_ro, callback_ro, keep_ro = foreign()
    pointer_ro[0].flags = 1
    local read_only_alias = sm.from_dlpack(pointer_ro, { copy = false })
    assert(tensor.state(read_only_alias).buffer.readonly)
    check.fails("read-only tensor storage", function() read_only_alias:set_(9, 1, 1) end)
    read_only_alias = nil
    jit.flush()
    for _ = 1, 3 do collectgarbage("collect") end
    assert(calls_ro() == 1 and keep_ro[1][1] == 1)
    callback_ro:free()
end

if device == "cuda" then
    local runtime = require("snowmoon.backend.cuda.runtime").load()
    local source = sm.arange(1, 7, { device = device, dtype = "int32" }):reshape({ 2, 3 }):transpose(1, 2)
    local state = tensor.state(source)
    local strides = ffi.new("int64_t[2]", source:strides())
    local shape = ffi.new("int64_t[2]", source:shape())
    local managed = ffi.new("sm_dlpack_legacy[1]")
    local dl = managed[0].dl_tensor
    dl.data, dl.ndim, dl.shape, dl.strides = state.buffer.data, 2, shape, strides
    dl.device.device_type, dl.device.device_id, dl.dtype.bits, dl.dtype.lanes = 2, runtime.device, 32, 1
    local pointer = ffi.cast("sm_dlpack_legacy *", managed)
    local alias = sm.from_dlpack(pointer, { copy = false })
    assert(alias:dtype() == "int32" and alias:device() == "cuda")
    check.tensor(alias, { 3, 2 }, { 1, 4, 2, 5, 3, 6 })
    check.fails("read-only tensor storage", function() alias:set_(9, 1, 1) end)
    alias = nil
    sm.memory.scope(function() end)
    local result = sm.from_dlpack(pointer)
    assert(result:dtype() == "int32" and result:device() == "cuda")
    check.tensor(result, { 3, 2 }, { 1, 4, 2, 5, 3, 6 })
    assert(source:numel() == 6 and managed ~= nil and strides ~= nil and shape ~= nil)
end

if arg[2] then
    ffi.cdef[[
        void *dlpack_torch_producer(bool legacy);
        bool dlpack_torch_consumer(void *pointer, bool legacy);
    ]]
    local torch = ffi.load(arg[2])
    local value = sm.tensor({ 2, 3, 5, 6 }, { 2, 2 }):transpose(1, 2)
    for _, legacy in ipairs({ false, true }) do
        local foreign_view = sm.from_dlpack(torch.dlpack_torch_producer(legacy), { legacy = legacy, copy = false })
        check.tensor(foreign_view, { 2, 2 }, { 2, 5, 3, 6 })
        foreign_view = nil
        sm.memory.scope(function() end)
        local pointer = sm.to_dlpack(value, { legacy = legacy }):take()
        assert(torch.dlpack_torch_consumer(pointer, legacy), "LibTorch parity failed")
        check.tensor(value, { 2, 2 }, { 2, 5, 3, 6 })
    end
    print("PASS LibTorch DLPack import and export in both ABIs, including foreign-thread release")
end

print("PASS " .. device .. " DLPack ownership, offsets, strided and scalar data, legacy ABI, and read-only aliases")
