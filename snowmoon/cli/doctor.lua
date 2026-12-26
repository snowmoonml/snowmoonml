-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local build = require("snowmoon.build_identity")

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

local function cuda_remedy(message)
    if ffi.os ~= "Linux" then
        return "Run this check on a Linux host with an NVIDIA GPU (compute capability 7.5 or newer)."
    end
    if message:match("^CUDA could not load libcuda%.so%.1") or message:match("^cuInit:") then
        return "Run 'nvidia-smi' to check the NVIDIA driver and GPU visibility."
    end
    if message:match("^CUDA could not load") then
        return "Install the CUDA 12 or 13 runtime, NVRTC, and cuBLAS libraries for this driver, or use --cuda-lib-dir."
    end
    if message:find("compute capability 7.5", 1, true) then
        return "Select an NVIDIA GPU with compute capability 7.5 or newer."
    end
    return "Check GPU visibility with 'nvidia-smi' and verify that the driver supports your CUDA libraries."
end

local function human(checks, status)
    local runtime, cpu, cuda, cache = checks.runtime, checks.cpu, checks.cuda, checks.cuda_cache
    if runtime.status == "ok" then
        local version = runtime.version:gsub("^LuaJIT ", "")
        print("LuaJIT  " .. version .. " (GC64)")
    else
        print("LuaJIT  " .. runtime.message)
    end
    if cpu.status == "ok" then
        print("CPU     Ready (Snowmoon " .. cpu.version .. ", build " .. build.id .. ")")
    elseif cpu.status == "error" then
        print("CPU     " .. cpu.message)
    end
    if cuda.status == "ok" then
        print(("CUDA    Ready (%s, compute %s)"):format(cuda.gpu, cuda.capability))
    elseif cuda.status == "error" then
        print("CUDA    " .. cuda.message)
    elseif cuda.status == "warning" then
        print("CUDA    Unavailable")
    end
    if cache.status == "warning" then
        print("Cache   " .. cache.message .. (cache.path and " (" .. cache.path .. ")" or ""))
    end

    print("")
    if status == 1 then
        print("Snowmoon could not start. Run 'make install' from the engine checkout.")
    elseif status == 2 then
        print("Snowmoon is ready for CPU use. " .. cuda_remedy(cuda.message))
    elseif cuda.status == "ok" then
        print("Snowmoon is ready for CPU and CUDA use.")
    else
        print("Snowmoon is ready for CPU use. CUDA is optional.")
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
        print(encode{ format = 1, ok = status == 0, build = build, checks = checks })
    else
        human(checks, status)
    end
    return status
end
