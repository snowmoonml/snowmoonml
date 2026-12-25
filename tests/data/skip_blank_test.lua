-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local path = os.tmpname()
local function write(text)
    local file = assert(io.open(path, "wb"))
    assert(file:write(text))
    assert(file:close())
end
local function drain(source)
    local result, cursor = {}, source:initial_cursor()
    while true do
        local value, next_cursor = source:read(cursor)
        if value == nil then break end
        result[#result + 1] = value
        cursor = next_cursor
    end
    source:close()
    return result
end

write("alpha\n\nbeta\n\n\ngamma\n")
local plain = drain(sm.data.lines(path))
assert(table.concat(plain, ",") == "alpha,,beta,,,gamma")
local skipped = drain(sm.data.lines(path, { skip_blank = true }))
assert(table.concat(skipped, ",") == "alpha,beta,gamma")
local skipped_id = function()
    local source = sm.data.lines(path, { skip_blank = true })
    local id = source:fingerprint()
    source:close()
    return id
end
local plain_id = function()
    local source = sm.data.lines(path)
    local id = source:fingerprint()
    source:close()
    return id
end
assert(skipped_id() ~= plain_id())
assert(plain_id():find("^lines%-v1:polynomial%-") ~= nil)
assert(skipped_id():find("^lines%-v1:skip_blank=1:polynomial%-") ~= nil)
check.fails("skip_blank must be a boolean", function() sm.data.lines(path, { skip_blank = 1 }) end)

write('1\n\n2\n\n3\n')
local default_jsonl = sm.data.jsonl(path)
local cursor = default_jsonl:initial_cursor()
local first, next_cursor = default_jsonl:read(cursor)
assert(first == 1)
check.fails("invalid JSONL record", function() default_jsonl:read(next_cursor) end)
default_jsonl:close()
local skipped_jsonl = sm.data.jsonl(path, { skip_blank = true })
check.tensor(sm.tensor(drain(sm.data.jsonl(path, { skip_blank = true })), { 3 }), { 3 }, { 1, 2, 3 })
skipped_jsonl:close()
check.fails("skip_blank must be a boolean", function() sm.data.jsonl(path, { skip_blank = "yes" }) end)

write('name,value\n\na,1\n\n\nb,2\n')
local csv_header = sm.data.csv(path, { header = true, skip_blank = true })
assert(table.concat(csv_header:header(), ",") == "name,value")
local rows = drain(csv_header)
assert(#rows == 2 and rows[1][1] == "a" and rows[1][2] == "1"
    and rows[2][1] == "b" and rows[2][2] == "2")
local csv_default = sm.data.csv(path, { header = true })
local default_rows = drain(csv_default)
assert(#default_rows > #rows)
check.fails("skip_blank must be a boolean", function() sm.data.csv(path, { skip_blank = false and 1 or 2 }) end)

write('value\n"a\n\nb"\n\n')
local multiline = sm.data.csv(path, { header = true, skip_blank = true })
local multiline_rows = drain(multiline)
assert(#multiline_rows == 1 and multiline_rows[1][1] == "a\n\nb")

os.remove(path)
print("PASS skip_blank options for line, JSONL, and CSV sources")
