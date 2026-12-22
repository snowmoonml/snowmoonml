-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local runtime = require("snowmoon.backend.cuda.runtime")
local check = require("tests.check")

local function libraries(versions, directory)
    local found = {}
    for _, version in ipairs(versions) do
        for _, name in ipairs({ "libcudart", "libnvrtc", "libcublas" }) do
            local path = (directory and directory .. "/" or "") .. name .. ".so." .. version
            found[path] = path
        end
    end
    return found
end

local function loader(found)
    return function(path) return assert(found[path], "missing " .. path) end
end

local function verify(driver, found, version, directory)
    local cudart, nvrtc, cublas = runtime.load_toolkit(driver, directory, loader(found))
    local prefix = directory and directory .. "/" or ""
    assert(cudart == prefix .. "libcudart.so." .. version)
    assert(nvrtc == prefix .. "libnvrtc.so." .. version)
    assert(cublas == prefix .. "libcublas.so." .. version)
end

local both = libraries({ 12, 13 })
verify(13050, both, 13)
verify(12060, both, 12)
both["libcublas.so.13"] = nil
verify(13050, both, 12)
both["libcudart.so.12"] = nil
check.fails("complete toolkit", function() runtime.load_toolkit(13050, nil, loader(both)) end)

local directory = "/cuda toolkit"
local explicit = libraries({ 12 }, directory)
for path, value in pairs(libraries({ 13 })) do explicit[path] = value end
verify(13050, explicit, 12, directory)
check.fails("complete toolkit", function() runtime.load_toolkit(12060, nil, loader(libraries({ 13 }))) end)
print("PASS CUDA toolkit selection, complete-set fallback and explicit directory")
