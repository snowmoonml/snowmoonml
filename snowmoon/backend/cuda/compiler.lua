local ffi = require("ffi")
local kernels = require("snowmoon.backend.cuda.kernels")
local runtime = require("snowmoon.backend.cuda.runtime")
local memory = require("snowmoon.core.memory")

ffi.cdef(kernels.declarations)
ffi.cdef[[
int nvrtcCreateProgram(void **program, const char *source, const char *name, int headers,
    const char *const *header_sources, const char *const *header_names);
int nvrtcCompileProgram(void *program, int count, const char *const *options);
int nvrtcGetProgramLogSize(void *program, size_t *bytes);
int nvrtcGetProgramLog(void *program, char *log);
int nvrtcGetPTXSize(void *program, size_t *bytes);
int nvrtcGetPTX(void *program, char *ptx);
int nvrtcDestroyProgram(void **program);
const char *nvrtcGetErrorString(int status);
]]

local compiler = {}
local module, functions = nil, {}
local byte = { bytes = 1, pointer = ffi.typeof("char *") }
local index = { bytes = ffi.sizeof("sm_index"), pointer = ffi.typeof("sm_index *") }

function compiler.compile(nvrtc, source)
    local function check(status, operation)
        if status ~= 0 then
            error(operation .. ": " .. ffi.string(nvrtc.nvrtcGetErrorString(status)), 2)
        end
    end

    local program = ffi.new("void *[1]")
    check(nvrtc.nvrtcCreateProgram(program, source or kernels.source, "snowmoon.cu", 0, nil, nil), "nvrtcCreateProgram")
    local ok, result = pcall(function()
        local options = ffi.new("const char *[3]", "--gpu-architecture=compute_80", "--std=c++11", "--fmad=false")
        local status = nvrtc.nvrtcCompileProgram(program[0], 3, options)
        local bytes = ffi.new("size_t[1]")
        if status ~= 0 then
            check(nvrtc.nvrtcGetProgramLogSize(program[0], bytes), "nvrtcGetProgramLogSize")
            local log = memory.allocate(tonumber(bytes[0]), byte, "cpu")
            check(nvrtc.nvrtcGetProgramLog(program[0], log), "nvrtcGetProgramLog")
            error("NVRTC could not compile Snowmoon kernels: " .. ffi.string(log), 0)
        end
        check(nvrtc.nvrtcGetPTXSize(program[0], bytes), "nvrtcGetPTXSize")
        local ptx = memory.allocate(tonumber(bytes[0]), byte, "cpu")
        check(nvrtc.nvrtcGetPTX(program[0], ptx), "nvrtcGetPTX")
        return ptx
    end)
    local destroy_status = nvrtc.nvrtcDestroyProgram(program)
    if not ok then
        error(result, 0)
    end
    check(destroy_status, "nvrtcDestroyProgram")
    return result
end

local function load_module(api, source)
    local driver = api.driver
    local ptx = compiler.compile(api.nvrtc, source)
    local compiled = ffi.new("void *[1]")
    api.check_driver(driver.cuModuleLoadData(compiled, ptx), "cuModuleLoadData")
    return ffi.gc(compiled[0], function(pointer) driver.cuModuleUnload(pointer) end)
end

local function find_kernel(api, owner, name)
    local handle = ffi.new("void *[1]")
    api.check_driver(api.driver.cuModuleGetFunction(handle, owner, name), name)
    return handle[0]
end

function compiler.metadata(...)
    local arrays, count = { ... }, 0
    for _, array in ipairs(arrays) do
        count = count + #array
    end
    count = math.max(1, count)
    local host, device = memory.allocate(count, index, "cpu"), memory.allocate(count, index, "cuda")
    local position = 0
    for _, array in ipairs(arrays) do
        for _, value in ipairs(array) do
            host[position] = value
            position = position + 1
        end
    end
    if position == 0 then
        host[0] = 0
    end
    memory.copy(device, "cuda", host, "cpu", count * index.bytes)
    return device
end

local function launch(api, handle, name, count, args, keepalive)
    local threads = 128
    local blocks = math.min(65535, math.ceil(count / threads))
    local parameters = ffi.new("void *[1]", args)
    api.check_driver(api.driver.cuLaunchKernel(handle, blocks, 1, 1, threads, 1, 1,
        0, nil, parameters, nil), name)
    api.check(api.cudart.cudaDeviceSynchronize(), name)
    -- Keep the owning pointer reachable until the synchronous launch completes.
    return keepalive
end

function compiler.launch(name, count, args, keepalive)
    local api = runtime.load()
    module = module or load_module(api)
    functions[name] = functions[name] or find_kernel(api, module, name)
    return launch(api, functions[name], name, count, args, keepalive)
end

function compiler.specialize(name, source)
    local api = runtime.load()
    local owner = load_module(api, source)
    local handle = find_kernel(api, owner, name)
    return function(count, args, keepalive)
        launch(api, handle, name, count, args, keepalive)
        return owner
    end
end

return compiler
