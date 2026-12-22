-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")

ffi.cdef[[
int getpid(void);
int usleep(unsigned int microseconds);
]]

return function(batch, mode, path)
    if mode == "crash" then os.exit(7) end
    if mode == "read" then
        local file = assert(io.open(path, "rb"))
        local data = assert(file:read("*a"))
        assert(file:close())
        return data
    end
    if mode == "slow" then ffi.C.usleep(150000) end
    if mode == "wait" then
        local found = false
        for _ = 1, 400 do
            local marker = io.open(path, "rb")
            if marker then
                marker:close()
                found = true
                break
            end
            ffi.C.usleep(10000)
        end
        assert(found, "the second worker never ran concurrently")
    elseif mode == "signal" then
        local marker = assert(io.open(path, "wb"))
        assert(marker:close())
    end
    if mode == "training" then
        local values, targets = {}, {}
        for index, text in ipairs(batch) do
            local value = assert(tonumber(text))
            values[index], targets[index] = value / 32, 0.6 * value / 32
        end
        return sm.tensor(values, { #values, 1 }), sm.tensor(targets, { #targets, 1 }), table.concat(batch, ",")
    end
    return sm.tensor(batch), nil, tonumber(ffi.C.getpid())
end
