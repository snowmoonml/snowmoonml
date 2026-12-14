local ffi = require("ffi")
local memory = require("snowmoon.core.memory")
local storage = require("snowmoon.core.storage")

local check = {}
local status_type = { bytes = ffi.sizeof("int"), pointer = ffi.typeof("int *") }

function check.status(indices, classes)
    if storage.indices_valid(indices.buffer, classes) then return nil end
    local status = memory.allocate(1, status_type, "cuda")
    memory.zero(status, "cuda", status_type.bytes)
    return status
end

function check.verify(status, label)
    if status == nil then return end
    local host = ffi.new("int[1]")
    memory.copy(host, "cpu", status, "cuda", status_type.bytes)
    assert(host[0] == 0, label .. " class out of range")
end

return check
