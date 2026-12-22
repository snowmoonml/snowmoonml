-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local memory = require("snowmoon.core.memory")
local storage = require("snowmoon.core.storage")

local check = {}
local status_type = { bytes = ffi.sizeof("int"), pointer = ffi.typeof("int *") }

function check.allocate_status()
    local status = memory.allocate(1, status_type, "cuda")
    memory.zero(status, "cuda", status_type.bytes)
    return status
end

function check.status(indices, classes, zero_padding)
    if storage.indices_valid(indices.buffer, classes, zero_padding) then return nil end
    return check.allocate_status()
end

function check.read(status)
    if status == nil then return 0 end
    local host = ffi.new("int[1]")
    memory.copy(host, "cpu", status, "cuda", status_type.bytes)
    return host[0]
end

function check.verify(status, label, message)
    if status == nil then return end
    assert(check.read(status) == 0, message or (label .. " class out of range"))
end

return check
