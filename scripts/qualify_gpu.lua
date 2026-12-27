-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local json = require("snowmoon.core.json")
local runtime = require("snowmoon.backend.cuda.runtime")

ffi.cdef[[
int cuDeviceGetPCIBusId(char *bus_id, int length, int device);
]]

local profile, release, previous = unpack(arg)
assert(release and release:match("^%d+[.%d]+$"), "expected an NVIDIA driver release")
local api = runtime.load()
local identity = runtime.describe(api)
local bus = ffi.new("char[32]")
api.check_driver(api.driver.cuDeviceGetPCIBusId(bus, ffi.sizeof(bus), api.device), "cuDeviceGetPCIBusId")
identity.pci_bus_id, identity.driver_release = ffi.string(bus):lower(), release
identity.driver_api, identity.driver = identity.driver, nil
local name = identity.gpu
if profile == "cuda-t4" then
    assert(api.capability == 75 and name:match("%f[%w]T4%f[%W]"), "cuda-t4 requires an NVIDIA T4")
elseif profile == "cuda-bf16" then
    assert(api.capability >= 80 and (name:match("%f[%w]A10G?%f[%W]") or name:match("%f[%w]L4%f[%W]")),
        "cuda-bf16 requires an NVIDIA A10, A10G, or L4")
else
    assert(profile == "nccl-2", "unknown GPU qualification profile")
end
assert(identity.pci_bus_id ~= "", "CUDA returned an empty PCI bus ID")
if previous then
    assert(identity.pci_bus_id ~= json.decode(previous).pci_bus_id,
        "NCCL qualification requires two distinct CUDA physical devices")
end
print(json.encode(identity))
