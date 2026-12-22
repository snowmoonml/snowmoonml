-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")

ffi.cdef[[
int hipInit(unsigned int flags);
int hipGetDeviceCount(int *count);
int hipSetDevice(int device);
int hipRuntimeGetVersion(int *version);
int hipDeviceGetName(char *name, int length, int device);
const char *hipGetErrorString(int status);
int hipDeviceSynchronize(void);
int hipMalloc(void **pointer, size_t bytes);
int hipFree(void *pointer);
int hipMemcpyWithStream(void *destination, const void *source, size_t bytes, int kind, void *stream);
int hipMemsetAsync(void *pointer, int value, size_t bytes, void *stream);
int hipModuleLoadData(void **module, const void *image);
int hipModuleUnload(void *module);
int hipModuleGetFunction(void **function, void *module, const char *name);
int hipModuleLaunchKernel(void *function, unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz, unsigned int shared_bytes,
    void *stream, void **arguments, void **extra);
]]

local runtime = {}
local instance

function runtime.library(name, directory, load)
    local prefix = directory and directory .. "/" or ""
    local ok, result = pcall(load or ffi.load, prefix .. "lib" .. name .. ".so")
    assert(ok, "ROCm could not load " .. prefix .. "lib" .. name .. ".so: " .. tostring(result))
    return result
end

function runtime.load()
    if instance then return instance end
    assert(ffi.os == "Linux" and ffi.arch == "x64", "ROCm requires x86-64 Linux")
    local directory = os.getenv("SNOWMOON_ROCM_LIB_DIR")
    local hip = runtime.library("amdhip64", directory)
    local function check(status, name)
        if status ~= 0 then error(name .. ": " .. ffi.string(hip.hipGetErrorString(status)), 2) end
    end
    check(hip.hipInit(0), "hipInit")
    local value = ffi.new("int[1]")
    check(hip.hipGetDeviceCount(value), "hipGetDeviceCount")
    assert(value[0] > 0, "ROCm found no visible AMD GPU")
    check(hip.hipSetDevice(0), "hipSetDevice")
    check(hip.hipRuntimeGetVersion(value), "hipRuntimeGetVersion")
    local name = ffi.new("char[256]")
    check(hip.hipDeviceGetName(name, ffi.sizeof(name), 0), "hipDeviceGetName")
    instance = { hip = hip, rtc = runtime.library("hiprtc", directory), blas = runtime.library("rocblas", directory),
        check = check, name = ffi.string(name), version = tonumber(value[0]) }
    return instance
end

function runtime.is_available()
    local ok, err = pcall(runtime.load)
    if ok then return true end
    return false, tostring(err)
end

return runtime
