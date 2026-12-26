-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ranks = { version = 0, build_identity = 0, core = 1, backend = 2, ops = 3, autograd = 4, nn = 5, optim = 5, data = 5, metrics = 5,
    jit = 6, checkpoint = 6, distributed = 6, interop = 6, testing = 6, generation = 6,
    diagnostics = 6, eval = 7, public = 8, cli = 9 }
local files = assert(io.popen("find snowmoon.lua snowmoon -type f -name '*.lua'"))
local count = 0
for path in files:lines() do
    local source = path == "snowmoon.lua" and "public" or path:match("^snowmoon/([^/]+)/")
        or path:match("^snowmoon/([^/.]+)%.lua$")
    assert(ranks[source], "unknown layer in " .. path)
    count = count + 1
    local number = 0
    for line in io.lines(path) do
        number = number + 1
    end
    assert(number <= 1000, path .. " has " .. number
        .. " lines; split responsibility-focused modules instead of growing a monolith")
    number = 0
    for line in io.lines(path) do
        number = number + 1
        if not line:match("^%s*%-%-") then
            for _, module in line:gmatch("%f[%w_]require%f[^%w_]%s*%(?%s*(['\"])([%w_.]+)%1") do
                local target = module == "snowmoon" and "public" or module:match("^snowmoon%.([%w_]+)")
                if target then
                    assert(ranks[target] and (target == source or ranks[target] < ranks[source]),
                        ("%s:%d: %s cannot require %s"):format(path, number, source, module))
                end
            end
        end
    end
end
assert(files:close() and count > 0, "could not scan Snowmoon modules")
print(("PASS layer dependencies (%d Lua files)"):format(count))
