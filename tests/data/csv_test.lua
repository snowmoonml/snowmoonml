-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local identify = require("examples.data_fingerprint")

local path, relocated, checkpoint_path = os.tmpname(), os.tmpname(), os.tmpname()
local function write(name, content)
    local file = assert(io.open(name, "wb"))
    assert(file:write(content))
    assert(file:close())
end

local ok, failure = pcall(function()
    local content = 'name,note,empty\r\n'
        .. '"Ada, Lovelace","said ""hello""",\r\n'
        .. 'Grace,"multi word",tail\r\n'
        .. '"trailing,",plain,\r\n'
    write(path, content)
    write(relocated, content)
    local source = sm.data.csv(path, { header = true })
    assert(source:header()[1] == "name" and source:header()[2] == "note" and source:header()[3] == "empty")
    assert(source:initial_cursor() > 0)
    assert(source:fingerprint() == "csv-v1:delimiter=44:quote=34:header=1:lines-v1:polynomial-257-65599:" .. identify(content))
    local options = { batch_size = 1, collate_id = "csv-row-v1", collate = function(rows) return rows[1] end }
    local loader = sm.data.stream(source, options)
    local first = loader()
    assert(first[1] == "Ada, Lovelace" and first[2] == 'said "hello"' and first[3] == "")
    local saved = loader:state_dict()
    local second_source = sm.data.csv(relocated, { header = true })
    local restored = sm.data.stream(second_source, options)
    restored:load_state_dict(saved)
    local second = restored()
    assert(second[1] == "Grace" and second[2] == "multi word" and second[3] == "tail")
    local third = restored()
    assert(third[1] == "trailing," and third[2] == "plain" and third[3] == "")
    assert(restored() == nil and restored:state_dict().position == 3)
    second_source:close()
    second_source:close()
    check.fails("CSV source is closed", function() second_source:read(saved.cursor) end)
    check.fails("CSV source is closed", function() second_source:header() end)
    source:close()
    check.fails("CSV source is closed", function() source:fingerprint() end)

    local no_header = sm.data.csv(path)
    assert(no_header:header() == nil)
    assert(no_header:initial_cursor() == 0)
    local raw = no_header:read(0)
    assert(raw[1] == "name" and raw[2] == "note" and raw[3] == "empty")
    local all, cursor = {}, 0
    while true do
        local row, next_cursor = no_header:read(cursor)
        if row == nil then break end
        all[#all + 1] = row
        cursor = next_cursor
    end
    assert(#all == 4 and all[2][1] == "Ada, Lovelace")
    no_header:close()

    local semicolon = os.tmpname()
    write(semicolon, "a; b;c\n1;2;3\n")
    local custom = sm.data.csv(semicolon, { delimiter = ";", quote = "'", header = true })
    assert(custom:header()[1] == "a" and custom:header()[2] == " b" and custom:header()[3] == "c")
    local row = custom:read(custom:initial_cursor())
    assert(row[1] == "1" and row[2] == "2" and row[3] == "3")
    custom:close()
    os.remove(semicolon)

    local malformed = os.tmpname()
    write(malformed, 'a,"unterminated\n')
    local bad = sm.data.csv(malformed)
    check.fails("unterminated quoted CSV field at byte 0", function() bad:read(0) end)
    bad:close()
    write(malformed, 'a,b"c,d\n')
    local bad_quote = sm.data.csv(malformed)
    check.fails("quote inside unquoted CSV field at byte 0", function() bad_quote:read(0) end)
    bad_quote:close()
    write(malformed, '"a"x,b\n')
    local bad_after = sm.data.csv(malformed)
    check.fails("unexpected character after quoted CSV field at byte 0", function() bad_after:read(0) end)
    bad_after:close()
    write(malformed, 'a,"bad\n')
    check.fails("unterminated quoted CSV field at byte 0", function()
        sm.data.csv(malformed, { header = true })
    end)
    write(malformed, "")
    check.fails("CSV header is missing", function() sm.data.csv(malformed, { header = true }) end)
    os.remove(malformed)

    local header_source = sm.data.csv(path, { header = true })
    check.fails("precedes the header", function() header_source:validate_cursor(0) end)
    check.fails("precedes the header", function() header_source:read(0) end)
    header_source:close()

    check.fails("CSV source options must be a table", function() sm.data.csv(path, "bad") end)
    check.fails("unknown CSV source option", function() sm.data.csv(path, { max_depth = 2 }) end)
    check.fails("delimiter must be a single", function() sm.data.csv(path, { delimiter = "::" }) end)
    check.fails("quote must be a single", function() sm.data.csv(path, { quote = "\n" }) end)
    check.fails("delimiter and quote must differ", function() sm.data.csv(path, { delimiter = ",", quote = "," }) end)
    check.fails("header must be a boolean", function() sm.data.csv(path, { header = 1 }) end)

    sm.checkpoint.save(checkpoint_path, { stream = loader }, { overwrite = true })
    local wrong = sm.data.csv(relocated)
    local wrong_stream = sm.data.stream(wrong, options)
    check.fails("stream dataset fingerprint mismatch", function()
        sm.checkpoint.load(checkpoint_path, { stream = wrong_stream })
    end)
    wrong:close()
end)
os.remove(path)
os.remove(relocated)
os.remove(checkpoint_path)
assert(ok, failure)
print("PASS CSV source parsing, header/cursor validation, malformed errors, options, checkpointing, and stream restore")
