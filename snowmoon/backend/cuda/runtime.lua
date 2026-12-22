-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")

ffi.cdef[[
int cudaGetDeviceCount(int *count);
int cudaRuntimeGetVersion(int *version);
int cudaGetDevice(int *device);
int cudaSetDevice(int device);
int cudaMalloc(void **pointer, size_t bytes);
int cudaFree(void *pointer);
int cudaMemGetInfo(size_t *free_bytes, size_t *total_bytes);
int cudaMemcpy(void *destination, const void *source, size_t bytes, int kind);
int cudaMemcpyAsync(void *destination, const void *source, size_t bytes, int kind, void *stream);
int cudaMemsetAsync(void *destination, int value, size_t bytes, void *stream);
int cudaGetLastError(void);
int cudaDeviceSynchronize(void);
const char *cudaGetErrorString(int status);

int cuInit(unsigned int flags);
int cuDeviceGetName(char *name, int length, int device);
int cuDriverGetVersion(int *version);
int cuDeviceGetAttribute(int *value, int attribute, int device);
int cuCtxGetCurrent(void **context);
int cuGetErrorString(int status, const char **message);
int cuModuleLoadData(void **module, const void *image);
int cuModuleUnload(void *module);
int cuModuleGetFunction(void **function, void *module, const char *name);
int cuLaunchKernel(void *function, unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz, unsigned int shared_bytes,
    void *stream, void **arguments, void **extra);
int nvrtcVersion(int *major, int *minor);
const char *nvrtcGetErrorString(int status);
]]

local runtime = {}
local instance
local capability_major, capability_minor = 75, 76
local toolkit_versions = { 13, 12 }

local function library(name)
    local ok, result = pcall(ffi.load, name)
    assert(ok, "CUDA could not load " .. name .. ": " .. tostring(result))
    return result
end

function runtime.load_toolkit(driver_version, directory, load)
    local loader = load or ffi.load
    local prefix = directory and directory .. "/" or ""
    local failures = {}
    for _, version in ipairs(toolkit_versions) do
        if driver_version >= version * 1000 then
            local suffix = ".so." .. version
            local ok, cudart, nvrtc, cublas = pcall(function()
                return loader(prefix .. "libcudart" .. suffix),
                    loader(prefix .. "libnvrtc" .. suffix), loader(prefix .. "libcublas" .. suffix)
            end)
            if ok then return cudart, nvrtc, cublas end
            failures[#failures + 1] = tostring(cudart)
        end
    end
    local reason = #failures > 0 and table.concat(failures, "\n") or "The driver needs CUDA 12 support or newer."
    error("CUDA could not load a complete toolkit compatible with the driver.\n" .. reason, 0)
end

function runtime.load()
    if instance then
        return instance
    end
    assert(ffi.os == "Linux", "CUDA requires a Linux host with an NVIDIA GPU")
    local driver = library("libcuda.so.1")

    local function check_driver(status, operation)
        if status ~= 0 then
            local message = ffi.new("const char *[1]")
            driver.cuGetErrorString(status, message)
            error(operation .. ": " .. (message[0] ~= nil and ffi.string(message[0]) or tostring(status)), 2)
        end
    end

    local value = ffi.new("int[1]")
    check_driver(driver.cuInit(0), "cuInit")
    check_driver(driver.cuDriverGetVersion(value), "cuDriverGetVersion")
    local cudart, nvrtc, cublas = runtime.load_toolkit(tonumber(value[0]), os.getenv("SNOWMOON_CUDA_LIB_DIR"))
    local function check(status, operation)
        if status ~= 0 then
            local message = cudart.cudaGetErrorString(status)
            error(operation .. ": " .. (message ~= nil and ffi.string(message) or tostring(status)), 2)
        end
    end
    check(cudart.cudaGetDeviceCount(value), "cudaGetDeviceCount")
    assert(value[0] > 0, "CUDA found no visible NVIDIA GPU")
    check(cudart.cudaGetDevice(value), "cudaGetDevice")
    local device = tonumber(value[0])
    check_driver(driver.cuDeviceGetAttribute(value, capability_major, device), "CUDA compute capability major")
    local major = tonumber(value[0])
    check_driver(driver.cuDeviceGetAttribute(value, capability_minor, device), "CUDA compute capability minor")
    local capability = major * 10 + tonumber(value[0])
    assert(capability >= 75, "Snowmoon CUDA requires compute capability 7.5 or newer")
    check(cudart.cudaSetDevice(device), "cudaSetDevice")
    local context = ffi.new("void *[1]")
    check_driver(driver.cuCtxGetCurrent(context), "cuCtxGetCurrent")
    assert(context[0] ~= nil, "CUDA did not initialize a primary context")

    local free_bytes, total_bytes = ffi.new("size_t[1]"), ffi.new("size_t[1]")
    local function memory_info()
        check(cudart.cudaMemGetInfo(free_bytes, total_bytes), "cudaMemGetInfo")
        return tonumber(free_bytes[0]), tonumber(total_bytes[0])
    end
    instance = { driver = driver, cudart = cudart, nvrtc = nvrtc, cublas = cublas, memory_info = memory_info,
        device = device, capability = capability, check = check, check_driver = check_driver }
    return instance
end

function runtime.describe(api)
    local name = ffi.new("char[256]")
    api.check_driver(api.driver.cuDeviceGetName(name, ffi.sizeof(name), api.device), "cuDeviceGetName")
    local version = ffi.new("int[1]")
    api.check_driver(api.driver.cuDriverGetVersion(version), "cuDriverGetVersion")
    local driver = tonumber(version[0])
    api.check(api.cudart.cudaRuntimeGetVersion(version), "cudaRuntimeGetVersion")
    local function cuda_version(raw)
        return ("%d.%d"):format(math.floor(raw / 1000), math.floor(raw % 1000 / 10))
    end
    local major, minor = ffi.new("int[1]"), ffi.new("int[1]")
    local status = api.nvrtc.nvrtcVersion(major, minor)
    if status ~= 0 then error("nvrtcVersion: " .. ffi.string(api.nvrtc.nvrtcGetErrorString(status)), 2) end
    return {
        gpu = ffi.string(name),
        capability = ("%d.%d"):format(math.floor(api.capability / 10), api.capability % 10),
        driver = cuda_version(driver),
        runtime = cuda_version(tonumber(version[0])),
        nvrtc = ("%d.%d"):format(tonumber(major[0]), tonumber(minor[0])),
    }
end

function runtime.is_available()
    local ok, result = pcall(runtime.load)
    if ok then
        return true
    end
    return false, result
end

return runtime
