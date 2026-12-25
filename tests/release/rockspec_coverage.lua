-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local rockspec = arg[1] or "snowmoon-0.1.0-1.rockspec"
local input = assert(io.open(rockspec, "r"), "cannot read rockspec: " .. tostring(rockspec))
local listed = {}
for line in input:lines() do
    local module, path = line:match('^%s*%["([^"]+)"%]%s*=%s*"([^"]+)"')
    if module and path and path:sub(-4) == ".lua" and module:match("^snowmoon%.") then
        listed[path] = module
    end
end
input:close()
local files = assert(io.popen("find snowmoon -type f -name '*.lua'"))
local expected = {}
for path in files:lines() do expected[path] = true end
assert(files:close())
local missing, extra = {}, {}
for path in pairs(expected) do if not listed[path] then missing[#missing + 1] = path end end
for path, module in pairs(listed) do
    if not expected[path] then extra[#extra + 1] = module .. " -> " .. path end
end
table.sort(missing)
table.sort(extra)
assert(#missing == 0, "rockspec missing modules:\n  " .. table.concat(missing, "\n  "))
assert(#extra == 0, "rockspec lists missing files:\n  " .. table.concat(extra, "\n  "))
local count = 0
for _ in pairs(expected) do count = count + 1 end
print(("PASS rockspec covers all %d snowmoon Lua modules"):format(count))
