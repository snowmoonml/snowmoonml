local ffi = require("ffi")

ffi.cdef[[
void *opendir(const char *path);
int closedir(void *directory);
int access(const char *path, int mode);
]]

local function check_cache()
    if os.getenv("CUDA_CACHE_DISABLE") == "1" then
        return { status = "skipped", message = "Disabled by CUDA_CACHE_DISABLE" }
    end
    local home = os.getenv("HOME")
    local default = home and home ~= "" and home .. "/.nv/ComputeCache"
    local path = os.getenv("CUDA_CACHE_PATH") or default
    if not path or path:sub(1, 1) ~= "/" then
        return { status = "warning", message = "Set CUDA_CACHE_PATH to an absolute directory" }
    end
    local current = path:gsub("/+$", "")
    while true do
        if current == "" then current = "/" end
        local directory = ffi.C.opendir(current)
        if directory ~= nil then
            ffi.C.closedir(directory)
            if ffi.C.access(current, 3) ~= 0 then break end
            return { status = "ok", path = path, message = path == current and "Writable" or "Writable parent" }
        end
        if ffi.C.access(current, 0) == 0 or current == "/" then break end
        current = current:match("^(.*)/[^/]*$")
    end
    return { status = "warning", path = path, message = "Check directory permissions" }
end

local function check_cuda(checks, required)
    local runtime = require("snowmoon.backend.cuda.runtime")
    local compiler = require("snowmoon.backend.cuda.compiler")
    local api = runtime.load()
    local info = runtime.describe(api)
    local target = compiler.target(api.nvrtc, api.capability)
    checks.cuda = { status = "ok", required = required, gpu = info.gpu, capability = info.capability,
        driver_api = info.driver, runtime = info.runtime, nvrtc = info.nvrtc, target = "compute_" .. target }
    checks.cuda_cache = check_cache()
    -- The module load checks that the driver accepts NVRTC's PTX.
    compiler.specialized_enqueue('extern "C" __global__ void snowmoon_probe() {}')
end

local function encode(value)
    if type(value) == "string" then
        return '"' .. value:gsub('[%z\1-\31"\\]', function(character)
            if character == '"' or character == "\\" then return "\\" .. character end
            return ("\\u%04x"):format(character:byte())
        end) .. '"'
    end
    if type(value) ~= "table" then return tostring(value) end
    local keys, entries = {}, {}
    for key in pairs(value) do keys[#keys + 1] = key end
    table.sort(keys)
    for i, key in ipairs(keys) do entries[i] = encode(key) .. ":" .. encode(value[key]) end
    return "{" .. table.concat(entries, ",") .. "}"
end

local function problem_message(problem)
    local message = tostring(problem)
    return message:match("^[^\n]-%.lua:%d+: (.*)$") or message
end

local function human(checks)
    local runtime, cpu, cuda, cache = checks.runtime, checks.cpu, checks.cuda, checks.cuda_cache
    if runtime.status == "ok" then
        print("LuaJIT: " .. runtime.version .. " (GC64) at " .. runtime.path)
    else
        print("LuaJIT: " .. runtime.message)
    end
    if cpu.status == "ok" then
        print("Snowmoon " .. cpu.version .. ": " .. cpu.path)
        print("CPU tensor check: OK")
    elseif cpu.status == "error" then
        print("CPU tensor check: " .. cpu.message)
    end
    if cuda and cuda.gpu then
        print(("CUDA: %s, compute capability %s, driver API %s, runtime %s, NVRTC %s, target %s")
            :format(cuda.gpu, cuda.capability, cuda.driver_api, cuda.runtime, cuda.nvrtc, cuda.target))
    end
    if cache then print("CUDA JIT cache: " .. cache.message .. (cache.path and " (" .. cache.path .. ")" or "")) end
    if cuda then
        if cuda.status == "ok" then print("CUDA kernel compile and driver load: OK")
        elseif cuda.status ~= "skipped" then print("CUDA unavailable: " .. cuda.message) end
    end
end

return function()
    local required = os.getenv("SNOWMOON_DOCTOR_REQUIRE_CUDA") == "1"
    local checks = { runtime = { status = "skipped" }, cpu = { status = "skipped" },
        cuda = { status = "skipped", required = required }, cuda_cache = { status = "skipped" } }
    local status = 0
    local ready, issue = pcall(function()
        assert(ffi.abi("gc64"), "Snowmoon requires GC64")
    end)
    checks.runtime = { status = ready and "ok" or "error", version = jit.version,
        gc64 = ready, path = os.getenv("SNOWMOON_DOCTOR_LUAJIT") or "current runtime",
        message = not ready and problem_message(issue) or nil }
    if ready then
        local cpu, result = pcall(function()
            local sm = require("snowmoon")
            assert(sm.tensor({ 2, 3 }):sum():get() == 5, "Unexpected CPU tensor sum")
            return { status = "ok", version = require("snowmoon.version"),
                path = assert(package.searchpath("snowmoon", package.path)) }
        end)
        checks.cpu = cpu and result or { status = "error", message = problem_message(result) }
    end
    if checks.cpu.status == "ok" then
        local cuda, reason = pcall(check_cuda, checks, required)
        if not cuda then
            checks.cuda.status = required and "error" or "warning"
            checks.cuda.message = problem_message(reason)
            if required then status = 2 end
        end
    else
        status = 1
    end
    if os.getenv("SNOWMOON_DOCTOR_JSON") == "1" then
        print(encode{ format = 1, ok = status == 0, checks = checks })
    else
        if checks.cuda_cache.status == "skipped" and not checks.cuda_cache.message then checks.cuda_cache = nil end
        human(checks)
    end
    return status
end
