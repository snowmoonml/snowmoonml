-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local allocator = require("snowmoon.backend.metal.allocator")
local capture = require("snowmoon.core.capture")
local memory = require("snowmoon.core.memory")
local replay = require("snowmoon.core.replay")

ffi.cdef[[
struct sm_metal;
struct sm_metal *sm_metal_open(char *error, size_t capacity);
void sm_metal_close(struct sm_metal *context);
const char *sm_metal_error(struct sm_metal *context);
int sm_metal_compile(struct sm_metal *context, const char *source);
size_t sm_metal_max_buffer(struct sm_metal *context);
size_t sm_metal_allocated(struct sm_metal *context);
size_t sm_metal_recommended_limit(struct sm_metal *context);
size_t sm_metal_submissions(struct sm_metal *context);
void *sm_metal_allocate(struct sm_metal *context, size_t length, void **contents);
void sm_metal_release(void *buffer);
int sm_metal_synchronize(struct sm_metal *context);
int sm_metal_dispatch(struct sm_metal *context, const char *name, void *const *buffers,
    size_t buffer_count, const void *parameters, size_t parameter_bytes, size_t count,
    size_t width, int whole_groups);
int sm_metal_fill_zero(struct sm_metal *context, void *buffer, size_t length);
int sm_metal_matmul(struct sm_metal *context, void *left, void *right, void *output,
    size_t lhs_offset, size_t rhs_offset, size_t rows, size_t columns, size_t inner,
    size_t lhs_stride, size_t rhs_stride, int transpose_left, int transpose_right);
void *memmove(void *destination, const void *source, size_t bytes);
]]

local metal = {}
local library, context, compiled, pool
local supported = { float32 = true, int32 = true, int64 = true, bool = true }

local function check(api, current, status)
    if status == 0 then error(ffi.string(api.sm_metal_error(current)), 2) end
end

local function load()
    if not context then
        assert(ffi.os == "OSX" and ffi.arch == "arm64", "Metal requires macOS on Apple silicon")
        local path = assert(package.searchpath("snowmoon._metal", package.cpath),
            "Metal needs the native bridge. Install Snowmoon or build it with make metal-native.")
        library = ffi.load(path)
        local message = ffi.new("char[1024]")
        local active = library.sm_metal_open(message, ffi.sizeof(message))
        assert(active ~= nil, ffi.string(message))
        local api = library
        context = ffi.gc(active, function(pointer) api.sm_metal_close(pointer) end)
        pool = allocator.new({
            allocated = function() return tonumber(api.sm_metal_allocated(context)) end,
            collect = memory.collect,
            synchronize = function() check(api, context, api.sm_metal_synchronize(context)) end,
            allocate = function(length)
                local contents = ffi.new("void *[1]")
                local buffer = api.sm_metal_allocate(context, length, contents)
                if buffer == nil then return nil, ffi.string(api.sm_metal_error(context)) end
                return buffer, contents[0]
            end,
            release = function(buffer) api.sm_metal_release(buffer) end,
        }, tonumber(api.sm_metal_recommended_limit(context)))
    end
    return context, library
end

function metal.is_available()
    local ok, message = pcall(load)
    if ok then return true end
    return false, tostring(message)
end

function metal.allocate(bytes, format)
    assert(supported[format.name], "Metal storage does not support " .. format.name)
    local current, api = load()
    if bytes == 0 then return end
    local length = math.ceil(bytes / 4) * 4
    assert(length < 2^32 and length <= tonumber(api.sm_metal_max_buffer(current)),
        "Metal tensor exceeds the buffer size limit")
    local buffer, contents = pool.allocate(length)
    local pointer = ffi.gc(ffi.cast(format.pointer, contents), function() api.sm_metal_release(buffer) end)
    return pointer, buffer
end

function metal.synchronize()
    local current, api = load()
    check(api, current, api.sm_metal_synchronize(current))
end

function metal.stats()
    local current, api = load()
    local stats = pool.stats()
    stats.command_buffers = tonumber(api.sm_metal_submissions(current))
    return stats
end

function metal.set_memory_limit(bytes)
    capture.require_eager("setting the Metal memory limit")
    replay.reject("setting the Metal memory limit")
    load()
    pool.set_limit(bytes)
end

function metal.copy(destination, source, bytes)
    metal.synchronize()
    ffi.C.memmove(destination, source, bytes)
end

function metal.zero(pointer, bytes, storage)
    if storage then
        local current, api = load()
        check(api, current, api.sm_metal_fill_zero(current, storage.native, math.ceil(bytes / 4) * 4))
    else
        metal.synchronize()
        ffi.fill(pointer, bytes)
    end
end

function metal.dispatch(name, buffers, parameters, count, groups)
    if count == 0 then return end
    -- Metal device arguments must refer to distinct storage. Check before
    -- opening the device or encoding a dispatch.
    local handles = ffi.new("void *[?]", #buffers)
    for index, buffer in ipairs(buffers) do
        local handle = buffer.native
        assert(handle ~= nil, "missing Metal buffer")
        for previous = 0, index - 2 do
            assert(handles[previous] ~= handle, "Metal shader buffer bindings overlap")
        end
        handles[index - 1] = handle
    end
    local current, api = load()
    if not compiled then
        check(api, current, api.sm_metal_compile(current, require("snowmoon.backend.metal.kernels")))
        compiled = true
    end
    check(api, current, api.sm_metal_dispatch(current, name, handles, #buffers,
        parameters, ffi.sizeof(parameters), count, 64, groups and 1 or 0))
    return buffers
end

function metal.matmul(output, plan, a, b, a_transpose, b_transpose, a_stride, b_stride)
    local current, api = load()
    check(api, current, api.sm_metal_matmul(current, a.buffer.native, b.buffer.native, output.buffer.native,
        a.offset * 4, b.offset * 4, plan.rows, plan.columns, plan.inner, a_stride, b_stride,
        a_transpose and 1 or 0, b_transpose and 1 or 0))
end

return metal
