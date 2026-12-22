-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local runtime = require("snowmoon.backend.rocm.runtime")

ffi.cdef[[
int hiprtcCreateProgram(void **program, const char *source, const char *name, int headers,
    const char *const *header_sources, const char *const *header_names);
int hiprtcCompileProgram(void *program, int count, const char *const *options);
int hiprtcGetProgramLogSize(void *program, size_t *bytes);
int hiprtcGetProgramLog(void *program, char *log);
int hiprtcGetCodeSize(void *program, size_t *bytes);
int hiprtcGetCode(void *program, char *code);
int hiprtcDestroyProgram(void **program);
const char *hiprtcGetErrorString(int status);
]]

local compiler = {}
local module, kernels = nil, {}
local width = 128

function compiler.compile(rtc, source, target)
    local function check(status, name)
        if status ~= 0 then error(name .. ": " .. ffi.string(rtc.hiprtcGetErrorString(status)), 2) end
    end
    assert(target == nil or target:match("^gfx[%da-f]+$"), "invalid offline ROCm target")
    local program = ffi.new("void *[1]")
    check(rtc.hiprtcCreateProgram(program, source, "snowmoon.hip", 0, nil, nil), "hiprtcCreateProgram")
    local ok, result = pcall(function()
        local flags = ffi.new("const char *[2]")
        flags[0] = "-ffp-contract=off"
        local architecture = target and ("--gpu-architecture=" .. target)
        if architecture then flags[1] = architecture end
        -- HIPRTC queries the selected GPU when no architecture is supplied.
        local status = rtc.hiprtcCompileProgram(program[0], architecture and 2 or 1, flags)
        local size = ffi.new("size_t[1]")
        if status ~= 0 then
            check(rtc.hiprtcGetProgramLogSize(program[0], size), "hiprtcGetProgramLogSize")
            local log = ffi.new("char[?]", tonumber(size[0]) + 1)
            check(rtc.hiprtcGetProgramLog(program[0], log), "hiprtcGetProgramLog")
            error("HIPRTC could not compile Snowmoon kernels: " .. ffi.string(log), 0)
        end
        check(rtc.hiprtcGetCodeSize(program[0], size), "hiprtcGetCodeSize")
        assert(size[0] > 0, "HIPRTC returned empty code")
        local code = ffi.new("char[?]", tonumber(size[0]))
        check(rtc.hiprtcGetCode(program[0], code), "hiprtcGetCode")
        return code
    end)
    local status = rtc.hiprtcDestroyProgram(program)
    if not ok then error(result, 0) end
    check(status, "hiprtcDestroyProgram")
    return result
end

function compiler.launch(name, count, params, grouped)
    if count == 0 then return end
    local groups = grouped and count or math.ceil(count / width)
    assert(groups * width < 2^32, "ROCm dispatch exceeds the grid size limit")
    local api = runtime.load()
    if not module then
        local code = compiler.compile(api.rtc, require("snowmoon.backend.rocm.kernels").source)
        local output = ffi.new("void *[1]")
        api.check(api.hip.hipModuleLoadData(output, code), "hipModuleLoadData")
        local hip = api.hip
        module = ffi.gc(output[0], function(handle)
            hip.hipDeviceSynchronize()
            hip.hipModuleUnload(handle)
        end)
    end
    local kernel = kernels[name]
    if not kernel then
        local output = ffi.new("void *[1]")
        api.check(api.hip.hipModuleGetFunction(output, module, name), "hipModuleGetFunction " .. name)
        kernel, kernels[name] = output[0], output[0]
    end
    local arguments = ffi.new("void *[1]")
    arguments[0] = params
    api.check(api.hip.hipModuleLaunchKernel(kernel, groups, 1, 1, width, 1, 1, 0, nil, arguments, nil), name)
end

return compiler
