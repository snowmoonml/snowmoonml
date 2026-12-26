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
local storage = require("snowmoon.core.storage")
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
void free(void *pointer);
void *dlopen(const char *filename, int flags);
void *dlsym(void *handle, const char *symbol);
]]

local dlpack = {}
local formats = { float32 = { 2, 32 }, float64 = { 2, 64 }, float16 = { 2, 16 }, bfloat16 = { 4, 16 }, int32 = { 0, 32 },
    int64 = { 0, 64 }, bool = { 6, 8 } }
local tags = {}
for name, tag in pairs(formats) do tags[tag[1] * 256 + tag[2]] = name end
local extended = {
    [0 * 256 + 8] = { target = "int32", bytes = 1, ctype = "int8_t *" },
    [0 * 256 + 16] = { target = "int32", bytes = 2, ctype = "int16_t *" },
    [1 * 256 + 8] = { target = "int32", bytes = 1, ctype = "uint8_t *" },
    [1 * 256 + 16] = { target = "int32", bytes = 2, ctype = "uint16_t *" },
    [1 * 256 + 32] = { target = "int64", bytes = 4, ctype = "uint32_t *" },
}
local kinds = { [false] = "sm_dlpack_versioned", [true] = "sm_dlpack_legacy" }
local methods, handles = {}, setmetatable({}, { __mode = "k" })
local handle_type = { __index = methods, __metatable = "Snowmoon DLPack handle" }
local cpu, cuda = 1, 2
local alignment, exact, max_rank = 256, 2^53, 64
local native
local export_owners = {}
local shared_versions = {}
local shared_deleters = {}

local function release_export(pointer)
    local key = tonumber(ffi.cast("uintptr_t", pointer))
    export_owners[key] = nil
    shared_versions[key] = nil
    ffi.C.free(ffi.cast("void *", pointer))
end

local function zero_copy_deleter(legacy)
    local key = legacy and "legacy" or "versioned"
    local callback = shared_deleters[key]
    if callback == nil then
        callback = ffi.cast(legacy and "void (*)(sm_dlpack_legacy *)" or "void (*)(sm_dlpack_versioned *)",
            release_export)
        shared_deleters[key] = callback
    end
    return callback
end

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
            or (key == "copy" and type(value) == "boolean")
            or (not importing and key == "read_only" and type(value) == "boolean")
            or (importing and key == "device"),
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
    local copy = options.copy ~= false
    local read_only = options.read_only == true
    if not copy and input.buffer.readonly then
        assert(not legacy, "legacy zero-copy DLPack export cannot preserve read-only storage")
        read_only = true
    end
    if read_only then
        assert(not legacy, "legacy DLPack export does not support read_only")
    end
    if not copy then
        assert(input.buffer.device == "cpu" or input.buffer.device == "cuda",
            "zero-copy DLPack export requires a CPU or CUDA tensor")
        local device_type, device_id = cpu, 0
        if input.buffer.device == "cuda" then
            synchronize()
            device_type, device_id = cuda, runtime.load().device
        end
        local tag = formats[input.buffer.dtype]
        local metadata_bytes = ffi.sizeof(kinds[legacy]) + rank * 2 * ffi.sizeof("int64_t")
        local base = math.ceil(metadata_bytes / alignment) * alignment
        local allocation = ffi.new("void *[1]")
        assert(ffi.C.posix_memalign(allocation, alignment, base) == 0, "could not allocate DLPack tensor")
        local pointer = ffi.cast(kinds[legacy] .. " *", allocation[0])
        ffi.fill(pointer, metadata_bytes)
        local key = tonumber(ffi.cast("uintptr_t", pointer))
        local callback = zero_copy_deleter(legacy)
        pointer.deleter = callback
        local owner = value:detach()
        export_owners[key] = { callback = callback, value = owner }
        shared_versions[key] = storage.share_version(input.buffer)
        pointer = ffi.gc(pointer, release)
        if not legacy then pointer.version.major, pointer.flags = 1, read_only and 1 or 0 end
        local dl = pointer.dl_tensor
        dl.device.device_type, dl.device.device_id, dl.ndim = device_type, device_id, rank
        dl.dtype.code, dl.dtype.bits, dl.dtype.lanes = tag[1], tag[2], 1
        if rank > 0 then
            dl.shape = ffi.cast("int64_t *", ffi.cast("uint8_t *", pointer) + ffi.sizeof(kinds[legacy]))
            dl.strides = dl.shape + rank
            for i = 1, rank do dl.shape[i - 1], dl.strides[i - 1] = input.shape[i], input.strides[i] end
        end
        dl.byte_offset = input.offset * dtype.resolve(input.buffer.dtype).bytes
        if input.count > 0 then dl.data = ffi.cast("uint8_t *", input.buffer.data) end
        local handle = setmetatable({}, handle_type)
        handles[handle] = { pointer = pointer, legacy = legacy }
        return handle
    end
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
    if not legacy then pointer.version.major, pointer.flags = 1, read_only and 3 or 2 end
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
    local key = dl.dtype.code * 256 + dl.dtype.bits
    local format = tags[key]
    local extension = not format and extended[key] or nil
    assert(dl.dtype.lanes == 1 and (format or extension), "unsupported DLPack dtype")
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
    local item = format and dtype.resolve(format) or nil
    local item_bytes = item and item.bytes or extension.bytes
    local offset = tonumber(dl.byte_offset)
    assert(offset < exact and offset % item_bytes == 0 and offset + (last + 1) * item_bytes < exact,
        "invalid DLPack byte offset or storage span")
    assert(count == 0 or dl.data ~= nil, "nonempty DLPack tensor has no data")
    if extension then
        assert(kind == cpu, "widened DLPack import is unavailable for CUDA tensors")
        local base
        if count > 0 then
            local address = ffi.cast("uintptr_t", dl.data)
            assert(address % item_bytes == 0 and address + offset + (last + 1) * item_bytes - 1 >= address,
                "DLPack tensor has an unaligned address or invalid storage span")
            base = ffi.cast("uint8_t *", dl.data) + offset
        end
        return nil, { extended = extension, shape = shape, strides = strides, count = count,
            pointer = base, readonly = read_only }, id
    end
    local data
    if count > 0 then
        local address = ffi.cast("uintptr_t", dl.data)
        assert(address % item_bytes == 0 and address + offset + (last + 1) * item_bytes - 1 >= address,
            "DLPack tensor has an unaligned address or invalid storage span")
        data = ffi.cast(item.pointer, ffi.cast("uint8_t *", dl.data) + offset)
    end
    local buffer = { data = data, device = kind == cpu and "cpu" or "cuda", dtype = format, version = 0,
        readonly = read_only }
    local shared_key = tonumber(ffi.cast("uintptr_t", pointer))
    if shared_versions[shared_key] then buffer.version_ref = shared_versions[shared_key] end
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
    if view == nil then
        assert(options.copy ~= false, "zero-copy DLPack import cannot widen integer dtype")
        local descriptor = buffer
        local target = options.device == nil and "cpu" or device.normalize(options.device)
        local values, coordinates = {}, {}
        for axis = 1, #descriptor.shape do coordinates[axis] = 0 end
        local reader = ffi.cast(descriptor.extended.ctype, descriptor.pointer)
        for linear = 0, descriptor.count - 1 do
            local element = 0
            for axis = 1, #descriptor.shape do element = element + coordinates[axis] * descriptor.strides[axis] end
            values[linear + 1] = tonumber(reader[element])
            for axis = #descriptor.shape, 1, -1 do
                coordinates[axis] = coordinates[axis] + 1
                if coordinates[axis] < descriptor.shape[axis] then break end
                coordinates[axis] = 0
            end
        end
        local result = tensor.new(values, descriptor.shape, { device = target,
            dtype = descriptor.extended.target })
        if handle then pointer = value:take() end
        release(pointer)
        return result
    end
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
