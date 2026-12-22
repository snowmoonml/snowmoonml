-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local compiler = require("snowmoon.backend.rocm.compiler")
local runtime = require("snowmoon.backend.rocm.runtime")
local source = require("snowmoon.backend.rocm.kernels").source

local function check_code_object(code, target)
    assert(#code >= 64 and code:sub(1, 6) == "\127ELF\2\1", "expected a 64-bit little-endian ELF header")
    local object_type, machine = code:byte(17), code:byte(19)
    assert(object_type == 3 and machine == 224 and code:byte(18) == 0 and code:byte(20) == 0,
        "expected a linked AMDGPU code object (ET_DYN, EM_AMDGPU)")
    for _, name in ipairs({ "elementwise", "copy_strided", "reduce_values", "matmul_strided", "select_class" }) do
        local symbol = "sm_hip_" .. name
        assert(code:find(symbol .. "\0", 1, true), "AMDGPU code object is missing " .. symbol)
    end
    local architecture = code:match("amdgcn%-amd%-amdhsa%-%-(gfx[%da-f]+)")
    assert(architecture == target,
        ("AMDGPU code object target mismatch (expected %s, found %s)"):format(target, tostring(architecture)))
end

local target = assert(arg[1], "expected a gfx architecture or mock")
if target ~= "mock" then
    local rtc = runtime.library("hiprtc", os.getenv("SNOWMOON_ROCM_LIB_DIR"))
    local code = compiler.compile(rtc, source, target)
    check_code_object(ffi.string(code, ffi.sizeof(code)), target)
    print(("PASS linked AMDGPU code object for %s (%d bytes)"):format(target, ffi.sizeof(code)))
    return
end

local mock, destroyed, expected_target, fail = {}, 0
local token = ffi.cast("void *", 1)
function mock.hiprtcCreateProgram(output, text, name, headers)
    assert(text == source and name == "snowmoon.hip" and headers == 0)
    output[0] = token
    return 0
end

function mock.hiprtcCompileProgram(program, count, options)
    assert(program == token and ffi.string(options[0]) == "-ffp-contract=off")
    assert(count == (expected_target and 2 or 1))
    if expected_target then assert(ffi.string(options[1]) == "--gpu-architecture=" .. expected_target) end
    return fail and 6 or 0
end

function mock.hiprtcGetProgramLogSize(_, size) size[0] = 20; return 0 end
function mock.hiprtcGetProgramLog(_, log) ffi.copy(log, "mock compiler error"); return 0 end
function mock.hiprtcGetCodeSize(_, size) size[0] = 4; return 0 end
function mock.hiprtcGetCode(_, code) ffi.copy(code, "\127ELF", 4); return 0 end
function mock.hiprtcDestroyProgram(program)
    assert(program[0] == token)
    destroyed = destroyed + 1
    return 0
end

local function compiled(arch)
    expected_target = arch
    local code = compiler.compile(mock, source, arch)
    assert(ffi.string(code, 4) == "\127ELF")
end

compiled(nil)
compiled("gfx942")
fail = true
local ok, message = pcall(compiler.compile, mock, source, "gfx942")
assert(not ok and message:find("mock compiler error", 1, true))
assert(destroyed == 3, "HIPRTC program must be destroyed on success and failure")
assert(not pcall(compiler.compile, mock, source, "invalid target"))
assert(destroyed == 3)
local incomplete = "\127ELF\2\1" .. string.rep("\0", 10) .. "\3\0\224\0" .. string.rep("\0", 44)
local accepted, problem = pcall(check_code_object, incomplete, "gfx942")
assert(not accepted and problem:find("missing sm_hip_elementwise", 1, true), "empty code object must fail")
print("PASS ROCm compiler target selection and cleanup with a mock HIPRTC")
