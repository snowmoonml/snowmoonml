-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local path, relocated, checkpoint_path = os.tmpname(), os.tmpname(), os.tmpname()
local function write(name, content)
    local file = assert(io.open(name, "wb"))
    assert(file:write(content))
    assert(file:close())
end

local ok, failure = pcall(function()
    local lines = {}
    for index = 1, 7 do lines[index] = '{"id":' .. index .. '}' end
    local content = table.concat(lines, "\n") .. "\n"
    write(path, content)
    write(relocated, content)
    local function collect(source, batch_size)
        local loader = sm.data.stream(source, { batch_size = batch_size or 1 })
        local records = {}
        for batch in loader do
            for _, record in ipairs(batch) do records[#records + 1] = record.id end
        end
        return records
    end
    local shards, seen = {}, {}
    for index = 1, 3 do
        local shard = sm.data.shard(sm.data.jsonl(path), { index = index, count = 3 })
        assert(shard:fingerprint():find("shard%-v1:index=" .. index .. ":count=3:", 1) ~= nil)
        shards[index] = collect(shard, 2)
        for _, id in ipairs(shards[index]) do
            assert(seen[id] == nil and id >= 1 and id <= 7)
            seen[id] = true
        end
        shard:close()
        shard:close()
        check.fails("shard source is closed", function() shard:fingerprint() end)
        check.fails("shard source is closed", function() shard:initial_cursor() end)
    end
    assert(table.concat(shards[1], ",") == "1,4,7")
    assert(table.concat(shards[2], ",") == "2,5")
    assert(table.concat(shards[3], ",") == "3,6")
    for id = 1, 7 do assert(seen[id]) end

    local single = sm.data.shard(sm.data.jsonl(path))
    assert(table.concat(collect(single), ",") == "1,2,3,4,5,6,7")
    single:close()

    local source = sm.data.jsonl(path)
    local shard = sm.data.shard(source, { index = 2, count = 3 })
    local loader = sm.data.stream(shard, { batch_size = 1 })
    assert(loader()[1].id == 2)
    local saved = loader:state_dict()
    local resumed_shard = sm.data.shard(sm.data.jsonl(relocated), { index = 2, count = 3 })
    local resumed = sm.data.stream(resumed_shard, { batch_size = 1 })
    resumed:load_state_dict(saved)
    assert(resumed()[1].id == 5)
    assert(resumed() == nil and resumed:state_dict().position == 2)
    resumed_shard:close()
    shard:close()
    check.fails("shard source is closed", function() shard:read(saved.cursor) end)

    local wrong_index = sm.data.shard(sm.data.jsonl(path), { index = 1, count = 3 })
    local wrong_stream = sm.data.stream(wrong_index, { batch_size = 1 })
    check.fails("stream dataset fingerprint mismatch", function()
        resumed:load_state_dict(wrong_stream:state_dict())
    end)
    wrong_index:close()

    local base_source = sm.data.jsonl(path)
    local base_shard = sm.data.shard(base_source, { index = 2, count = 3 })
    local cursor = base_shard:initial_cursor()
    base_shard:validate_cursor(cursor)
    local bad = { version = 1, position = 0, source = 0 }
    check.fails("cursor position", function() base_shard:validate_cursor(bad) end)
    bad = { version = 2, position = 1, source = 0 }
    check.fails("unsupported shard cursor version", function() base_shard:validate_cursor(bad) end)
    bad = { version = 1, position = 1, source = 0, extra = true }
    check.fails("unknown shard cursor field", function() base_shard:validate_cursor(bad) end)
    check.fails("not a record boundary", function()
        base_shard:validate_cursor({ version = 1, position = 1, source = 1 })
    end)
    base_shard:close()

    check.fails("shard source must implement", function() sm.data.shard({}) end)
    check.fails("shard source options must be a table", function()
        sm.data.shard(sm.data.jsonl(path), "bad")
    end)
    check.fails("unknown shard source option", function()
        sm.data.shard(sm.data.jsonl(path), { stride = 2 })
    end)
    check.fails("count must be an exact integer", function()
        sm.data.shard(sm.data.jsonl(path), { count = 0 })
    end)
    check.fails("index must be between", function()
        sm.data.shard(sm.data.jsonl(path), { index = 4, count = 3 })
    end)
    check.fails("count must be an exact integer", function()
        sm.data.shard(sm.data.jsonl(path), { count = 1.5 })
    end)

    sm.checkpoint.save(checkpoint_path, { data = loader }, { overwrite = true })
    local resumed2 = sm.data.stream(sm.data.shard(sm.data.jsonl(relocated), { index = 2, count = 3 }), { batch_size = 1 })
    sm.checkpoint.load(checkpoint_path, { data = resumed2 })
    assert(resumed2()[1].id == 5)
end)
os.remove(path)
os.remove(relocated)
os.remove(checkpoint_path)
assert(ok, failure)
print("PASS sharded source rewriting, per-shard streams, cursor validation, checkpoint restore, and errors")
