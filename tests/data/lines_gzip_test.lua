-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local files = require("snowmoon.core.checkpoint_file")

local base = os.tmpname()
os.remove(base)
local paths = {}
local function write(path, data)
    paths[#paths + 1] = path
    files.with_file(path, "wb", function(file) return file:write(data) end)
end
local function gzip_write(path, data)
    local plain, gz = base .. ".plain.tmp", path
    paths[#paths + 1] = plain
    write(plain, data)
    paths[#paths + 1] = gz
    assert(os.execute("gzip -c '" .. plain .. "' > '" .. gz .. "'") == 0, "gzip failed")
end
local function collect(source)
    local rows, cursor = {}, source:initial_cursor()
    while true do
        local row, next_cursor = source:read(cursor)
        if row == nil then break end
        rows[#rows + 1] = row
        cursor = next_cursor
    end
    return rows, cursor
end
local ok, failure = pcall(function()
    local text = "first\nsecond\r\nthird\n"
    local gz_text = base .. ".txt.gz"
    gzip_write(gz_text, text)
    local source = sm.data.lines(gz_text, { strip_cr = true })
    local identity = source:fingerprint()
    assert(identity:match("^lines%-gzip%-v1:"))
    local rows, finish = collect(source)
    assert(#rows == 3 and rows[1] == "first" and rows[2] == "second" and rows[3] == "third")
    assert(finish == #text)
    local cursor = 0
    local first, next_cursor = source:read(cursor)
    assert(first == "first" and next_cursor == 6)
    source:validate_cursor(next_cursor)
    check.fails("not a record boundary", function() source:validate_cursor(next_cursor + 1) end)
    local second = source:read(next_cursor)
    assert(second == "second")
    source:close()
    check.fails("line source is closed", function() source:read(0) end)

    local blank_gz = base .. ".blank.gz"
    gzip_write(blank_gz, "\n# comment\nvalue\n\n")
    local filtered = sm.data.lines(blank_gz, { skip_blank = true, comment = "#" })
    local filtered_rows = collect(filtered)
    assert(#filtered_rows == 1 and filtered_rows[1] == "value")
    filtered:close()

    local jsonl_gz = base .. ".jsonl.gz"
    gzip_write(jsonl_gz,
        '{"id":1,"nested":{"name":"a"}}\n{"id":2,"nested":{"name":"b"}}\n')
    local jsonl = sm.data.jsonl(jsonl_gz, { fields = { "id", "nested.name" } })
    local records, cursor2 = {}, jsonl:initial_cursor()
    while true do
        local value, next_value = jsonl:read(cursor2)
        if value == nil then break end
        records[#records + 1] = value
        cursor2 = next_value
    end
    assert(#records == 2 and records[1].id == 1 and records[1].nested.name == "a"
        and records[2].nested.name == "b")
    jsonl:close()

    local csv_gz = base .. ".csv.gz"
    gzip_write(csv_gz, "name,count,score,flag\na,2,1.5,true\nb,3,2.25,false\n")
    local csv = sm.data.csv(csv_gz, {
        header = true, columns = { "name", "count", "score", "flag" },
        types = { count = "int32", score = "float64", flag = "bool" },
    })
    local csv_rows, cursor3 = {}, csv:initial_cursor()
    while true do
        local row, next_row = csv:read(cursor3)
        if row == nil then break end
        csv_rows[#csv_rows + 1] = row
        cursor3 = next_row
    end
    assert(#csv_rows == 2 and csv_rows[1][1] == "a" and csv_rows[1][2] == 2
        and csv_rows[1][3] == 1.5 and csv_rows[1][4] == true and csv_rows[2][4] == false)
    csv:close()

    local limit = sm.data.lines(gz_text, { max_line_bytes = 4 })
    check.fails("max_line_bytes", function() limit:read(0) end)
    limit:close()

    local truncated = base .. ".truncated.gz"
    local valid = base .. ".valid.gz"
    gzip_write(valid, "one\ntwo\n")
    local content = files.with_file(valid, "rb", function(file) return file:read("*a") end)
    write(truncated, content:sub(1, #content - 4))
    check.fails("gzip", function() sm.data.lines(truncated) end)

    local external = sm.data.lines(gz_text, { fingerprint = "fixture-1", strip_cr = true })
    assert(external:fingerprint():match("external:%d+:fixture%-1$"))
    local plain = base .. ".plain.txt"
    write(plain, text)
    local plain_source = sm.data.lines(plain, { strip_cr = true })
    assert(plain_source:fingerprint():match("^lines%-v1:"))
    plain_source:close()
    external:close()
end)
for _, path in ipairs(paths) do os.remove(path) end
os.remove(base .. ".plain.tmp")
if not ok then error(failure, 0) end
print("PASS gzip line source: fingerprint, cursor validation, compression, JSONL/CSV composition, and errors")
