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
int nvrtcGetNumSupportedArchs(int *count);
int nvrtcGetSupportedArchs(int *architectures);
]]

local compiler = {}
local block_threads = 128
compiler.block_threads = block_threads
local module, functions = nil, {}
local byte = { bytes = 1, pointer = ffi.typeof("char *") }
local index = { bytes = ffi.sizeof("sm_index"), pointer = ffi.typeof("sm_index *") }

local function check(nvrtc, status, operation)
    if status ~= 0 then
        error(operation .. ": " .. ffi.string(nvrtc.nvrtcGetErrorString(status)), 2)
    end
end

function compiler.target(nvrtc, capability)
    local count = ffi.new("int[1]")
    check(nvrtc, nvrtc.nvrtcGetNumSupportedArchs(count), "nvrtcGetNumSupportedArchs")
    assert(count[0] > 0, "NVRTC reported no supported architectures")
    local supported = ffi.new("int[?]", count[0])
    check(nvrtc, nvrtc.nvrtcGetSupportedArchs(supported), "nvrtcGetSupportedArchs")
    local best = 0
    for index = 0, count[0] - 1 do
        local architecture = supported[index]
        if architecture <= capability then best = math.max(best, architecture) end
    end
    assert(best >= 75, ("NVRTC has no compatible target for CUDA compute capability %d"):format(capability))
    return best
end

function compiler.compile(nvrtc, architecture, source)
    local function verify(status, operation)
        check(nvrtc, status, operation)
    end
    local program = ffi.new("void *[1]")
    verify(nvrtc.nvrtcCreateProgram(program, source or kernels.source, "snowmoon.cu", 0, nil, nil), "nvrtcCreateProgram")
    local ok, result = pcall(function()
        local target = ("--gpu-architecture=compute_%d"):format(architecture)
        local options = ffi.new("const char *[3]", target, "--std=c++11", "--fmad=false")
        local status = nvrtc.nvrtcCompileProgram(program[0], 3, options)
        local bytes = ffi.new("size_t[1]")
        if status ~= 0 then
            verify(nvrtc.nvrtcGetProgramLogSize(program[0], bytes), "nvrtcGetProgramLogSize")
            local log = memory.allocate(tonumber(bytes[0]), byte, "cpu")
            verify(nvrtc.nvrtcGetProgramLog(program[0], log), "nvrtcGetProgramLog")
            error("NVRTC could not compile Snowmoon kernels: " .. ffi.string(log), 0)
        end
        verify(nvrtc.nvrtcGetPTXSize(program[0], bytes), "nvrtcGetPTXSize")
        local ptx = memory.allocate(tonumber(bytes[0]), byte, "cpu")
        verify(nvrtc.nvrtcGetPTX(program[0], ptx), "nvrtcGetPTX")
        return ptx
    end)
    local destroy_status = nvrtc.nvrtcDestroyProgram(program)
    if not ok then
        error(result, 0)
    end
    verify(destroy_status, "nvrtcDestroyProgram")
    return result
end

local function load_module(api, source)
    local driver = api.driver
    api.architecture = api.architecture or compiler.target(api.nvrtc, api.capability)
    local ptx = compiler.compile(api.nvrtc, api.architecture, source)
    local compiled = ffi.new("void *[1]")
    api.check_driver(driver.cuModuleLoadData(compiled, ptx), "cuModuleLoadData")
    return ffi.gc(compiled[0], function(pointer) driver.cuModuleUnload(pointer) end)
end

local function find_kernel(api, owner, name)
    local handle = ffi.new("void *[1]")
    api.check_driver(api.driver.cuModuleGetFunction(handle, owner, name), name)
    return handle[0]
end

function compiler.pack_metadata(destination, ...)
    local position = 0
    for slot = 1, select("#", ...) do
        local array = select(slot, ...)
        for _, value in ipairs(array) do
            destination[position] = value
            position = position + 1
        end
    end
    return position
end

function compiler.metadata(...)
    local count = 0
    for slot = 1, select("#", ...) do
        count = count + #select(slot, ...)
    end
    count = math.max(1, count)
    local host, device = memory.allocate(count, index, "cpu"), memory.allocate(count, index, "cuda")
    if compiler.pack_metadata(host, ...) == 0 then
        host[0] = 0
    end
    memory.copy(device, "cuda", host, "cpu", count * index.bytes)
    return device
end

local function enqueue(api, handle, name, count, args)
    local threads = block_threads
    local blocks = math.min(65535, math.ceil(count / threads))
    local parameters = ffi.new("void *[1]", args)
    api.check_driver(api.driver.cuLaunchKernel(handle, blocks, 1, 1, threads, 1, 1,
        0, nil, parameters, nil), name)
    return args
end

local function launch(api, handle, name, count, args, keepalive)
    enqueue(api, handle, name, count, args)
    api.check(api.cudart.cudaDeviceSynchronize(), name)
    -- Keep the owning pointer reachable until the synchronous launch completes.
    return keepalive
end

local function base_function(api, name)
    module = module or load_module(api)
    functions[name] = functions[name] or find_kernel(api, module, name)
    return functions[name]
end

function compiler.launch(name, count, args, keepalive)
    local api = runtime.load()
    return launch(api, base_function(api, name), name, count, args, keepalive)
end

function compiler.enqueue(name, count, args, output, inputs)
    local api = runtime.load()
    enqueue(api, base_function(api, name), name, count, args)
    -- Keep the tensor storage owners reachable through submission. The allocator
    -- can reuse the blocks on this stream, where later operations run in order.
    return output, inputs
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

function compiler.specialized_enqueue(source)
    local api = runtime.load()
    local owner, handles = load_module(api, source), {}
    return function(name, count, args, output, inputs)
        handles[name] = handles[name] or find_kernel(api, owner, name)
        enqueue(api, handles[name], name, count, args)
        return output, inputs
    end
end

return compiler
