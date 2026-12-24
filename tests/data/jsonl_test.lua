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
    local content = '{"id":1,"text":"alpha","nested":{"ok":true},"items":[1,2,null]}\n'
        .. '{"id":2,"text":"beta"}\n'
        .. 'null\n'
    write(path, content)
    write(relocated, content)
    local source = sm.data.jsonl(path)
    assert(source:fingerprint() == "jsonl-v1:max_depth=64:lines-v1:polynomial-257-65599:" .. identify(content))
    assert(source:initial_cursor() == 0)
    local loader = sm.data.stream(source, {
        batch_size = 1, collate_id = "jsonl-record-v1",
        collate = function(records) return records[1] end,
    })
    local first = loader()
    assert(first.id == 1 and first.text == "alpha" and first.nested.ok == true)
    assert(first.items[1] == 1 and first.items[2] == 2 and tostring(first.items[3]) == "null")
    local saved = loader:state_dict()
    local second_source = sm.data.jsonl(relocated)
    local restored = sm.data.stream(second_source, {
        batch_size = 1, collate_id = "jsonl-record-v1",
        collate = function(records) return records[1] end,
    })
    restored:load_state_dict(saved)
    local second = restored()
    assert(second.id == 2 and second.text == "beta")
    local third = restored()
    assert(tostring(third) == "null" and restored() == nil)
    assert(restored:state_dict().position == 3)
    second_source:close()
    source:close()
    second_source:close()
    check.fails("JSONL source is closed", function() source:read(0) end)
    check.fails("JSONL source is closed", function() source:fingerprint() end)

    local external = sm.data.jsonl(path, { fingerprint = "immutable-jsonl-v1", max_depth = 8 })
    assert(external:fingerprint() == ("jsonl-v1:max_depth=8:lines-v1:external:%d:immutable-jsonl-v1"):format(#content))
    assert(external:read(0).id == 1)
    external:close()

    local malformed = os.tmpname()
    write(malformed, '{"id":1}\n{bad}\n')
    local strict = sm.data.jsonl(malformed)
    local stream = sm.data.stream(strict, { batch_size = 1 })
    local good = stream()
    assert(good[1].id == 1)
    local before = stream:state_dict()
    check.fails("invalid JSONL record at byte", function() stream() end)
    assert(stream:state_dict().position == before.position)
    assert(stream:state_dict().cursor == before.cursor)
    check.fails("invalid JSONL record at byte", function() stream() end)
    local separate = sm.data.jsonl(malformed)
    check.fails("invalid JSONL record at byte", function() separate:read(8) end)
    separate:close()
    strict:close()
    os.remove(malformed)

    local nested = os.tmpname()
    write(nested, '{"a":{"b":1}}\n')
    local shallow = sm.data.jsonl(nested, { max_depth = 1 })
    check.fails("invalid JSONL record at byte 0", function() shallow:read(0) end)
    shallow:close()
    local blank = os.tmpname()
    write(blank, '\n')
    local blank_source = sm.data.jsonl(blank)
    check.fails("invalid JSONL record at byte 0", function() blank_source:read(0) end)
    blank_source:close()
    os.remove(nested)
    os.remove(blank)

    check.fails("JSONL source options must be a table", function() sm.data.jsonl(path, "bad") end)
    check.fails("unknown JSONL source option", function() sm.data.jsonl(path, { skip_blank = true }) end)
    check.fails("max_depth must be a positive", function() sm.data.jsonl(path, { max_depth = 0 }) end)
    check.fails("max_depth must be a positive", function() sm.data.jsonl(path, { max_depth = 1.5 }) end)

    sm.checkpoint.save(checkpoint_path, { stream = loader }, { overwrite = true })
    local wrong = sm.data.jsonl(relocated, { max_depth = 8 })
    local wrong_stream = sm.data.stream(wrong, {
        batch_size = 1, collate_id = "jsonl-record-v1",
        collate = function(records) return records[1] end,
    })
    check.fails("stream dataset fingerprint mismatch", function()
        sm.checkpoint.load(checkpoint_path, { stream = wrong_stream })
    end)
    wrong:close()
end)
os.remove(path)
os.remove(relocated)
os.remove(checkpoint_path)
assert(ok, failure)
print("PASS JSONL source decoding, strict errors, cursor restore, depth/fingerprint settings, and checkpoint validation")
