-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local bit = require("bit")
local capture = require("snowmoon.core.capture")
local device = require("snowmoon.core.device")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local memory = require("snowmoon.core.memory")
local replay = require("snowmoon.core.replay")
local runtime = require("snowmoon.backend.cuda.runtime")
local tensor = require("snowmoon.core.tensor")

ffi.cdef[[
typedef struct { int32_t device_type, device_id; } sm_dlpack_device;
typedef struct { uint8_t code, bits; uint16_t lanes; } sm_dlpack_dtype;
typedef struct {
    void *data;
    sm_dlpack_device device;
    int32_t ndim;
    sm_dlpack_dtype dtype;
    int64_t *shape, *strides;
    uint64_t byte_offset;
} sm_dlpack_tensor;
typedef struct sm_dlpack_legacy {
    sm_dlpack_tensor dl_tensor;
    void *manager_ctx;
    void (*deleter)(struct sm_dlpack_legacy *);
} sm_dlpack_legacy;
typedef struct sm_dlpack_versioned {
    struct { uint32_t major, minor; } version;
    void *manager_ctx;
    void (*deleter)(struct sm_dlpack_versioned *);
    uint64_t flags;
    sm_dlpack_tensor dl_tensor;
} sm_dlpack_versioned;
int posix_memalign(void **pointer, size_t alignment, size_t size);
void *dlopen(const char *filename, int flags);
void *dlsym(void *handle, const char *symbol);
]]

local dlpack = {}
local formats = { float32 = { 2, 32 }, float64 = { 2, 64 }, float16 = { 2, 16 }, bfloat16 = { 4, 16 }, int32 = { 0, 32 },
    int64 = { 0, 64 }, bool = { 6, 8 } }
local tags = {}
for name, tag in pairs(formats) do tags[tag[1] * 256 + tag[2]] = name end
local kinds = { [false] = "sm_dlpack_versioned", [true] = "sm_dlpack_legacy" }
local methods, handles = {}, setmetatable({}, { __mode = "k" })
local handle_type = { __index = methods, __metatable = "Snowmoon DLPack handle" }
local cpu, cuda = 1, 2
local alignment, exact, max_rank = 256, 2^53, 64
local native

local function deleter(legacy)
    if not native then
        local path = assert(package.searchpath("snowmoon._dlpack", package.cpath),
            "DLPack export needs the native bridge. Run make dlpack-native or install Snowmoon.")
        -- Keep the deleters mapped for foreign consumers that outlive the Lua state.
        native = ffi.C.dlopen(path, 1)
        assert(native ~= nil, "cannot load Snowmoon DLPack bridge: " .. path)
    end
    local name = legacy and "legacy" or "versioned"
    local symbol = ffi.C.dlsym(native, "snowmoon_dlpack_free_" .. name)
    assert(symbol ~= nil, "Snowmoon DLPack bridge is missing its " .. name .. " deleter")
    return ffi.cast("void (*)(" .. kinds[legacy] .. " *)", symbol)
end

local function release(pointer)
    if pointer.deleter ~= nil then pointer.deleter(pointer) end
end

local function get_handle(self)
    return assert(handles[self], "DLPack handle was already consumed or closed")
end

function methods:take()
    capture.require_eager("transferring DLPack ownership")
    replay.reject("transferring DLPack ownership")
    local handle = get_handle(self)
    handles[self] = nil
    return ffi.gc(handle.pointer, nil)
end

function methods:close()
    if handles[self] then release(self:take()) end
end

local function options_for(options, importing)
    assert(options == nil or type(options) == "table", "expected DLPack options")
    options = options or {}
    for key, value in pairs(options) do
        assert((key == "legacy" and type(value) == "boolean")
            or (importing and ((key == "copy" and type(value) == "boolean") or key == "device")),
            "invalid DLPack option: " .. tostring(key))
    end
    return options
end

local function synchronize(expected)
    local api = runtime.load()
    local current = ffi.new("int[1]")
    api.check(api.cudart.cudaGetDevice(current), "cudaGetDevice for DLPack")
    assert(current[0] == api.device and (expected == nil or expected == api.device),
        "DLPack CUDA device must match Snowmoon's active device")
    api.check(api.cudart.cudaDeviceSynchronize(), "cudaDeviceSynchronize for DLPack")
end

function dlpack.export(value, options)
    capture.require_eager("exporting DLPack")
    replay.reject("exporting DLPack")
    options = options_for(options, false)
    local input = assert(tensor.state(value), "DLPack export expects a tensor")
    local rank = #input.shape
    assert(rank <= max_rank, "DLPack tensor rank exceeds 64")
    local legacy = options.legacy == true
    local free = deleter(legacy)
    if input.buffer.device == "cuda" then synchronize() end
    if input.buffer.device ~= "cpu" or not layout.is_contiguous(input) then
        value = value:detach():to("cpu")
        input = tensor.state(value)
    end
    local tag = formats[input.buffer.dtype]
    local bytes = input.count * dtype.resolve(input.buffer.dtype).bytes
    local metadata_bytes = ffi.sizeof(kinds[legacy]) + rank * 2 * ffi.sizeof("int64_t")
    local base = math.ceil(metadata_bytes / alignment) * alignment
    assert(bytes + base < exact, "DLPack export exceeds the exact integer range")
    local allocation = ffi.new("void *[1]")
    assert(ffi.C.posix_memalign(allocation, alignment, bytes + base) == 0, "could not allocate DLPack tensor")
    local pointer = ffi.gc(ffi.cast(kinds[legacy] .. " *", allocation[0]), free)
    ffi.fill(pointer, metadata_bytes)
    pointer.deleter = free
    if not legacy then pointer.version.major, pointer.flags = 1, 2 end
    local dl = pointer.dl_tensor
    dl.device.device_type, dl.ndim = cpu, rank
    dl.dtype.code, dl.dtype.bits, dl.dtype.lanes = tag[1], tag[2], 1
    if rank > 0 then
        dl.shape = ffi.cast("int64_t *", ffi.cast("uint8_t *", pointer) + ffi.sizeof(kinds[legacy]))
        dl.strides = dl.shape + rank
        local strides = layout.contiguous(input.shape)
        for i = 1, rank do dl.shape[i - 1], dl.strides[i - 1] = input.shape[i], strides[i] end
    end
    if bytes > 0 then
        dl.data = ffi.cast("uint8_t *", pointer) + base
        memory.copy(dl.data, "cpu", input.buffer.data + input.offset, "cpu", bytes, input)
    end
    local handle = setmetatable({}, handle_type)
    handles[handle] = { pointer = pointer, legacy = legacy }
    return handle
end

local function describe(pointer, legacy)
    local read_only = true
    if not legacy then
        assert(pointer.version.major == 1, "unsupported DLPack major version")
        local flags = tonumber(pointer.flags)
        assert(flags ~= nil and flags >= 0 and flags < 2^53, "unsupported DLPack tensor flags")
        assert(flags <= 7, "unsupported DLPack tensor flags")
        assert(bit.band(flags, 4) == 0, "DLPack sub-byte padded tensors are not supported")
        read_only = bit.band(flags, 1) == 1
    end
    local dl = pointer.dl_tensor
    local format = tags[dl.dtype.code * 256 + dl.dtype.bits]
    assert(dl.dtype.lanes == 1 and format, "unsupported DLPack dtype")
    local kind, id = dl.device.device_type, dl.device.device_id
    assert((kind == cpu and id == 0) or (kind == cuda and id >= 0), "DLPack requires a CPU or CUDA tensor")
    local rank = dl.ndim
    assert(rank >= 0 and rank <= max_rank and (rank == 0 or dl.shape ~= nil), "invalid DLPack tensor shape or rank")
    assert(legacy or pointer.version.minor < 2 or rank == 0 or dl.strides ~= nil,
        "DLPack 1.2 and newer require explicit strides")
    local shape = {}
    for i = 1, rank do
        local extent = tonumber(dl.shape[i - 1])
        assert(extent >= 0 and extent < exact, "invalid DLPack dimension")
        shape[i] = extent
    end
    local strides, count = layout.contiguous(shape)
    local last = 0
    for i = 1, rank do
        if dl.strides ~= nil then strides[i] = tonumber(dl.strides[i - 1]) end
        assert(strides[i] >= 0 and strides[i] < exact, "DLPack requires nonnegative strides in exact integer range")
        if count > 0 then last = last + (shape[i] - 1) * strides[i] end
    end
    local item = dtype.resolve(format)
    local offset = tonumber(dl.byte_offset)
    assert(offset < exact and offset % item.bytes == 0 and offset + (last + 1) * item.bytes < exact,
        "invalid DLPack byte offset or storage span")
    assert(count == 0 or dl.data ~= nil, "nonempty DLPack tensor has no data")
    local data
    if count > 0 then
        local address = ffi.cast("uintptr_t", dl.data)
        assert(address % item.bytes == 0 and address + offset + (last + 1) * item.bytes - 1 >= address,
            "DLPack tensor has an unaligned address or invalid storage span")
        data = ffi.cast(item.pointer, ffi.cast("uint8_t *", dl.data) + offset)
    end
    local buffer = { data = data, device = kind == cpu and "cpu" or "cuda", dtype = format, version = 0,
        readonly = read_only }
    return tensor.alias({ buffer = buffer }, shape, strides, 0, count), buffer, id
end

function dlpack.import(value, options)
    capture.require_eager("importing DLPack")
    replay.reject("importing DLPack")
    options = options_for(options, true)
    local handle = handles[value]
    local pointer, legacy
    if handle then
        assert(options.legacy == nil or options.legacy == handle.legacy, "DLPack handle ABI does not match legacy option")
        pointer, legacy = handle.pointer, handle.legacy
    else
        local typed_legacy = ffi.istype("sm_dlpack_legacy *", value)
        local typed_versioned = ffi.istype("sm_dlpack_versioned *", value)
        assert(typed_legacy or typed_versioned or ffi.istype("void *", value),
            "expected a live DLPack handle or managed tensor pointer (cast foreign pointers to void *)")
        assert(not (typed_legacy and options.legacy == false) and not (typed_versioned and options.legacy == true),
            "DLPack pointer ABI does not match legacy option")
        legacy = typed_legacy or options.legacy == true
        -- Use a fresh pointer object so foreign pointer variables cannot prolong a Lua finalizer.
        pointer = ffi.cast(kinds[legacy] .. " *", ffi.cast("uintptr_t", value))
        assert(pointer ~= nil, "DLPack pointer is null")
    end
    local view, buffer, id = describe(pointer, legacy)
    local target = options.device == nil and buffer.device or device.normalize(options.device)
    if options.copy == false then
        assert(target == buffer.device,
            "zero-copy DLPack import requires matching source and target devices")
        if buffer.device == "cuda" then synchronize(id) end
        if handle then pointer = value:take() end
        buffer.owner = ffi.gc(pointer, release)
        return view
    end
    if buffer.device == "cuda" then synchronize(id) end
    if target == "cuda" and buffer.device == "cpu" then synchronize() end
    local result = view:to(target)
    if target == "cuda" then synchronize() end
    if handle then pointer = value:take() end
    release(pointer)
    return result
end

return dlpack
