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

do
    local source = sm.tensor({ 1, 2, 3, 4, 5, 6 }, { 2, 3 })
    local view = source:transpose(1, 2):slice(1, 2, 3)
    local handle = sm.to_dlpack(view, { copy = false })
    local pointer = handle:take()
    assert(pointer.version.major == 1 and pointer.flags == 0)
    assert(pointer.dl_tensor.device.device_type == 1 and pointer.dl_tensor.ndim == 2)
    local state = tensor.state(view)
    assert(ffi.cast("uintptr_t", pointer.dl_tensor.data) == ffi.cast("uintptr_t", state.buffer.data))
    source:set_(99, 1, 2)
    local alias = sm.from_dlpack(pointer, { copy = false })
    check.tensor(alias, { 2, 2 }, { 99, 5, 3, 6 })
    alias:set_(7, 2, 1)
    assert(source:get(1, 3) == 7)
    alias = nil
    jit.flush()
    for _ = 1, 3 do collectgarbage("collect") end
    local legacy_handle = sm.to_dlpack(view, { copy = false, legacy = true })
    local legacy_pointer = legacy_handle:take()
    local read_only = sm.from_dlpack(legacy_pointer, { legacy = true, copy = false })
    check.fails("read-only tensor storage", function() read_only:set_(9, 1, 1) end)
    read_only = nil
    jit.flush()
    for _ = 1, 3 do collectgarbage("collect") end
    local owner = sm.tensor({ 11, 12, 13, 14 }, { 2, 2 })
    local owned = sm.to_dlpack(owner, { copy = false })
    owner = nil
    jit.flush()
    for _ = 1, 3 do collectgarbage("collect") end
    local retained = sm.from_dlpack(owned, { copy = false })
    check.tensor(retained, { 2, 2 }, { 11, 12, 13, 14 })
    retained = nil
    jit.flush()
    for _ = 1, 3 do collectgarbage("collect") end
    local closed_handle = sm.to_dlpack(source, { copy = false })
    closed_handle:close()
    closed_handle:close()
    check.fails("already consumed or closed", function() closed_handle:take() end)
    check.fails("invalid DLPack option", function() sm.to_dlpack(source, { copy = "no" }) end)
    check.fails("legacy DLPack export does not support read_only", function()
        sm.to_dlpack(source, { copy = false, legacy = true, read_only = true })
    end)
    local ro_zero = sm.to_dlpack(view, { copy = false, read_only = true })
    local ro_pointer = ro_zero:take()
    assert(ro_pointer.version.major == 1 and ro_pointer.flags == 1ULL)
    local ro_alias = sm.from_dlpack(ro_pointer, { copy = false })
    check.fails("read-only tensor storage", function() ro_alias:set_(9, 1, 1) end)
    ro_alias = nil
    ro_pointer = nil
    jit.flush()
    for _ = 1, 3 do collectgarbage("collect") end
    local ro_copy = sm.to_dlpack(sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }), { copy = true, read_only = true }):take()
    assert(ro_copy.version.major == 1 and ro_copy.flags == 3ULL)
    check.tensor(sm.from_dlpack(ro_copy), { 2, 2 }, { 1, 2, 3, 4 })
end

do
    -- Zero-copy callbacks are shared per ABI rather than allocated per export.
    local callback_source = sm.tensor({ 1, 2, 3, 4 }, { 2, 2 })
    for index = 1, 5000 do
        local handle = sm.to_dlpack(callback_source, { copy = false })
        if index % 2 == 0 then
            handle:close()
        else
            local pointer = handle:take()
            local alias = sm.from_dlpack(pointer, { copy = false })
            assert(alias:numel() == 4)
            alias = nil
            pointer = nil
        end
        if index % 128 == 0 then
            jit.flush()
            collectgarbage("step")
        end
    end
    jit.flush()
    for _ = 1, 3 do collectgarbage("collect") end

    -- Zero-copy aliases share storage version validation with Snowmoon tensors.
    local source = sm.tensor({ 2, 3 }, { 2 }):requires_grad_()
    local squared = (source * source):sum()
    local handle = sm.to_dlpack(source, { copy = false })
    local pointer = handle:take()
    local alias = sm.from_dlpack(pointer, { copy = false })
    local version = source:version()
    alias:set_(5, 1)
    assert(source:get(1) == 5 and alias:version() == version + 1 and source:version() == version + 1)
    check.fails("was modified in place", function() squared:backward() end)
    alias = nil
    pointer = nil
    jit.flush()
    for _ = 1, 3 do collectgarbage("collect") end

    local readonly_source = sm.tensor({ 1, 2 }, { 2 }):requires_grad_()
    local readonly_handle = sm.to_dlpack(readonly_source, { copy = false, read_only = true })
    local readonly_pointer = readonly_handle:take()
    local readonly_alias = sm.from_dlpack(readonly_pointer, { copy = false })
    check.fails("read-only tensor storage", function() readonly_alias:set_(4, 1) end)
    assert(readonly_source:get(1) == 1)
    local reexport_handle = sm.to_dlpack(readonly_alias, { copy = false })
    local reexport_pointer = reexport_handle:take()
    assert(reexport_pointer.version.major == 1 and reexport_pointer.flags == 1ULL,
        "zero-copy re-export lost READ_ONLY")
    local reexported_alias = sm.from_dlpack(reexport_pointer, { copy = false })
    check.fails("read-only tensor storage", function() reexported_alias:set_(4, 1) end)
    check.fails("legacy zero-copy DLPack export cannot preserve read-only storage", function()
        sm.to_dlpack(readonly_alias, { copy = false, legacy = true })
    end)
    local legacy_copy = sm.to_dlpack(readonly_alias, { copy = true, legacy = true }):take()
    check.tensor(sm.from_dlpack(legacy_copy), { 2 }, { 1, 2 })
    reexported_alias = nil
    reexport_pointer = nil
    readonly_alias = nil
    readonly_pointer = nil
    legacy_copy = nil
    jit.flush()
    for _ = 1, 3 do collectgarbage("collect") end
end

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

do
    local function widened(code, bits, values, shape, expected, dtype_name, byte_offset)
        byte_offset = byte_offset or 0
        local data = ffi.new("uint8_t[32]")
        local raw = ffi.cast("uint8_t *", data)
        local bytes = bits / 8
        local function put(index, value)
            if bytes == 1 then raw[index + byte_offset] = value
            elseif bytes == 2 then ffi.cast("uint16_t *", raw + byte_offset)[index] = value
            else ffi.cast("uint32_t *", raw + byte_offset)[index] = value end
        end
        for index, value in ipairs(values) do put(index - 1, value) end
        local dimensions = ffi.new("int64_t[2]", { shape[1], shape[2] or 1 })
        local strides = {}
        local stride = 1
        for axis = #shape, 1, -1 do strides[axis] = stride; stride = stride * shape[axis] end
        local stride_array = ffi.new("int64_t[2]", { strides[1], strides[2] or 1 })
        local calls = 0
        local release = ffi.cast("void (*)(sm_dlpack_legacy *)", function() calls = calls + 1 end)
        local pointer = ffi.new("sm_dlpack_legacy[1]")
        pointer[0].deleter = release
        local dl = pointer[0].dl_tensor
        dl.data, dl.ndim, dl.shape, dl.strides = data, #shape, dimensions, stride_array
        dl.device.device_type, dl.dtype.code, dl.dtype.bits, dl.dtype.lanes = 1, code, bits, 1
        dl.byte_offset = byte_offset
        local alias = sm.from_dlpack(ffi.cast("sm_dlpack_legacy *", pointer))
        assert(alias:dtype() == dtype_name, "widened DLPack dtype mismatch")
        check.tensor(alias, shape, expected, 0)
        assert(calls == 1, "widened DLPack import did not release the producer")
        local zero_pointer = ffi.new("sm_dlpack_legacy[1]")
        zero_pointer[0].deleter = ffi.cast("void (*)(sm_dlpack_legacy *)", function() end)
        local zero = zero_pointer[0].dl_tensor
        zero.data, zero.ndim = data, #shape
        zero.shape, zero.strides = dimensions, stride_array
        zero.device.device_type, zero.dtype.code, zero.dtype.bits, zero.dtype.lanes = 1, code, bits, 1
        check.fails("cannot widen integer dtype", function()
            sm.from_dlpack(ffi.cast("sm_dlpack_legacy *", zero_pointer), { copy = false })
        end)
        release:free()
    end
    widened(0, 8, { 255, 2, 3, 4 }, { 2, 2 }, { -1, 2, 3, 4 }, "int32")
    widened(0, 16, { 65000, 1234 }, { 2 }, { -536, 1234 }, "int32")
    widened(1, 8, { 255, 0 }, { 2 }, { 255, 0 }, "int32")
    widened(1, 16, { 65535, 7 }, { 2 }, { 65535, 7 }, "int32")
    widened(1, 32, { 4294967295, 7 }, { 2 }, { 4294967295, 7 }, "int64")
    widened(1, 8, { 255, 0 }, { 2 }, { 255, 0 }, "int32", 4)
    widened(1, 16, { 65535, 7 }, { 2 }, { 65535, 7 }, "int32", 4)
    local misaligned_calls = 0
    local misaligned_release = ffi.cast("void (*)(sm_dlpack_legacy *)", function() misaligned_calls = misaligned_calls + 1 end)
    local misaligned_pointer = ffi.new("sm_dlpack_legacy[1]")
    misaligned_pointer[0].deleter = misaligned_release
    local misaligned = misaligned_pointer[0].dl_tensor
    local misaligned_data = ffi.new("uint16_t[8]")
    local misaligned_shape = ffi.new("int64_t[2]", { 2, 1 })
    local misaligned_strides = ffi.new("int64_t[2]", { 1, 1 })
    misaligned.data, misaligned.ndim, misaligned.shape, misaligned.strides = misaligned_data, 2, misaligned_shape, misaligned_strides
    misaligned.device.device_type, misaligned.dtype.code, misaligned.dtype.bits, misaligned.dtype.lanes = 1, 1, 16, 1
    misaligned.byte_offset = 1
    check.fails("invalid DLPack byte offset or storage span", function()
        sm.from_dlpack(ffi.cast("sm_dlpack_legacy *", misaligned_pointer))
    end)
    misaligned.byte_offset = 0
    misaligned.data = ffi.cast("void *", ffi.cast("uint8_t *", misaligned_data) + 1)
    check.fails("unaligned address", function()
        sm.from_dlpack(ffi.cast("sm_dlpack_legacy *", misaligned_pointer))
    end)
    assert(misaligned_calls == 0, "rejected widened input consumed the producer")
    misaligned_release:free()
end

do
    local base = sm.arange(1, 13, { dtype = "int64" }):reshape({ 3, 4 })
    local sliced = base:slice(2, 2, 3)
    local handle = sm.to_dlpack(sliced, { copy = false })
    local pointer = handle:take()
    assert(pointer.dl_tensor.byte_offset == 8)
    local copied_offset = sm.from_dlpack(pointer)
    check.tensor(copied_offset, { 3, 2 }, { 2, 3, 6, 7, 10, 11 }, 0)
    local view_handle = sm.to_dlpack(sliced, { copy = false })
    local view_pointer = view_handle:take()
    local aliased = sm.from_dlpack(view_pointer, { copy = false })
    local base_state, alias_state = tensor.state(base), tensor.state(aliased)
    assert(ffi.cast("uintptr_t", alias_state.buffer.data)
        == ffi.cast("uintptr_t", base_state.buffer.data) + 8)
    check.tensor(aliased, { 3, 2 }, { 2, 3, 6, 7, 10, 11 }, 0)
    aliased:set_(99, 1, 1)
    assert(base:get(1, 2) == 99LL)
    aliased = nil
    jit.flush()
    for _ = 1, 3 do collectgarbage("collect") end

    local booleans = sm.tensor({ 1, 0, 1, 1 }, { 2, 2 }, { dtype = "bool" })
    local boolean_copy = sm.from_dlpack(sm.to_dlpack(booleans))
    assert(boolean_copy:dtype() == "bool" and boolean_copy:get(1, 1) == true
        and boolean_copy:get(1, 2) == false and boolean_copy:get(2, 1) == true)
    local readonly_export = sm.to_dlpack(booleans, { copy = true, read_only = true }):take()
    assert(readonly_export.version.major == 1 and readonly_export.flags == 3ULL)
    local readonly_alias = sm.from_dlpack(readonly_export, { copy = false })
    assert(tensor.state(readonly_alias).buffer.readonly)
    check.fails("read-only tensor storage", function() readonly_alias:set_(false, 1, 1) end)
    readonly_alias = nil
    jit.flush()
    for _ = 1, 3 do collectgarbage("collect") end

    local rank64_shape = {}
    for index = 1, 64 do rank64_shape[index] = 1 end
    local rank64 = sm.tensor({ 1 }, rank64_shape)
    local rank64_copy = sm.from_dlpack(sm.to_dlpack(rank64))
    assert(#rank64_copy:shape() == 64 and rank64_copy:numel() == 1)
    local rank65_shape = {}
    for index = 1, 65 do rank65_shape[index] = 1 end
    check.fails("rank exceeds 64", function()
        sm.to_dlpack(sm.tensor({ 1 }, rank65_shape))
    end)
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

    local zero_copy_handle = sm.to_dlpack(source, { copy = false })
    local exported_pointer = zero_copy_handle:take()
    assert(exported_pointer.version.major == 1 and exported_pointer.flags == 0)
    assert(exported_pointer.dl_tensor.device.device_type == 2
        and exported_pointer.dl_tensor.device.device_id == runtime.device)
    local exported_state = tensor.state(source)
    assert(ffi.cast("uintptr_t", exported_pointer.dl_tensor.data)
        == ffi.cast("uintptr_t", exported_state.buffer.data))
    local exported_alias = sm.from_dlpack(exported_pointer, { copy = false })
    check.tensor(exported_alias, { 3, 2 }, { 1, 4, 2, 5, 3, 6 })
    exported_alias = nil
    jit.flush()
    for _ = 1, 3 do collectgarbage("collect") end
    local base = sm.arange(1, 13, { device = device, dtype = "int64" }):reshape({ 3, 4 })
    local sliced = base:slice(2, 2, 3)
    local offset_handle = sm.to_dlpack(sliced, { copy = false })
    local offset_pointer = offset_handle:take()
    assert(offset_pointer.dl_tensor.byte_offset == 8)
    local offset_copy = sm.from_dlpack(offset_pointer)
    check.tensor(offset_copy, { 3, 2 }, { 2, 3, 6, 7, 10, 11 }, 0)
    local offset_view_handle = sm.to_dlpack(sliced, { copy = false })
    local offset_view_pointer = offset_view_handle:take()
    local offset_view = sm.from_dlpack(offset_view_pointer, { copy = false })
    local base_state, view_state = tensor.state(base), tensor.state(offset_view)
    assert(ffi.cast("uintptr_t", view_state.buffer.data)
        == ffi.cast("uintptr_t", base_state.buffer.data) + 8)
    check.tensor(offset_view, { 3, 2 }, { 2, 3, 6, 7, 10, 11 }, 0)
    offset_view:set_(99, 1, 1)
    assert(base:get(1, 2) == 99LL)
    offset_view = nil
    jit.flush()
    for _ = 1, 3 do collectgarbage("collect") end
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

print("PASS " .. device .. " DLPack ownership, offsets, strided/scalar data, widened integers, legacy ABI, and read-only aliases")
