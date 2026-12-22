-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local compiler = require("snowmoon.backend.cuda.compiler")
local check = require("tests.check")

local architectures = { 89, 70, 75, 86, 80 }
local nvrtc = {
    nvrtcGetNumSupportedArchs = function(count)
        count[0] = #architectures
        return 0
    end,
    nvrtcGetSupportedArchs = function(result)
        for i, architecture in ipairs(architectures) do result[i - 1] = architecture end
        return 0
    end,
}
assert(compiler.target(nvrtc, 75) == 75)
assert(compiler.target(nvrtc, 86) == 86)
assert(compiler.target(nvrtc, 87) == 86)
assert(compiler.target(nvrtc, 120) == 89)
check.fails("no compatible target", function() compiler.target(nvrtc, 70) end)
print("PASS CUDA compiler target selection")
