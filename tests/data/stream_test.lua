-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local identify = require("examples.data_fingerprint")

local calls, fail_at = {}, nil
local source = {}
function source:fingerprint() return "cursor-fixture-v1" end
function source:initial_cursor() return { token = { index = 0 } } end
function source:validate_cursor(cursor)
    local index = cursor.token and cursor.token.index
    assert(type(index) == "number" and index >= 0 and index <= 5, "bad source cursor")
end
function source:read(cursor)
    local index = cursor.token.index + 1
    calls[#calls + 1] = index
    cursor.token.index = index
    if index == fail_at then error("read failed") end
    if index <= 5 then return index, cursor end
end

local fail_collation, seen = false, {}
local options = { batch_size = 2, collate_id = "trace-v1", collate = function(items)
    if fail_collation then error("collate failed") end
    seen[#seen + 1] = #items
    return table.concat(items, ","), nil, #items
end }
local stream = sm.data.stream(source, options)
local batch, missing, count = stream()
assert(batch == "1,2" and missing == nil and count == 2)
local saved = stream:state_dict()
local restored = sm.data.stream(source, options):load_state_dict(saved)
assert(#calls == 2 and saved.position == 2)
saved.cursor.token.index = 1
assert(restored:state_dict().cursor.token.index == 2)
fail_at = 4
check.fails("read failed", function() restored:next() end)
assert(restored:state_dict().position == 2 and restored:state_dict().cursor.token.index == 2)
fail_at, fail_collation = nil, true
check.fails("collate failed", function() restored:next() end)
assert(restored:state_dict().position == 2)
fail_collation = false
assert(restored:next() == "3,4")
assert(restored() == "5" and restored:state_dict().position == 5)
local terminal = restored:state_dict()
assert(terminal.exhausted and terminal.cursor.token.index == 5 and restored() == nil)
local calls_at_end = #calls
assert(sm.data.stream(source, options):load_state_dict(terminal)() == nil and #calls == calls_at_end)
assert(table.concat(seen, ",") == "2,2,1")

local dropping = sm.data.stream(source, { batch_size = 3, drop_last = true })
assert(table.concat(dropping(), ",") == "1,2,3" and dropping() == nil)
assert(dropping:state_dict().exhausted and dropping:state_dict().position == 5)
local bad = stream:state_dict()
bad.cursor.token.index = 9
check.fails("bad source cursor", function() stream:load_state_dict(bad) end)
bad.cursor = bad
check.fails("cycle", function() stream:load_state_dict(bad) end)
assert(stream:state_dict().cursor.token.index == 2)
check.fails("stream batch settings mismatch", function()
    sm.data.stream(source):load_state_dict(stream:state_dict())
end)
local reentrant
reentrant = sm.data.stream(source, { collate_id = "reentrant", collate = function() return reentrant:state_dict() end })
check.fails("callback is already running", function() reentrant() end)
assert(reentrant:state_dict().position == 0)

do
    local map_options = { batch_size = 2, map_id = "double-v1", map = function(item) return item * 2 end }
    local mapped = sm.data.stream(source, map_options)
    local first = mapped()
    assert(first[1] == 2 and first[2] == 4)
    local saved_map = mapped:state_dict()
    assert(saved_map.map_id == "double-v1")
    local resumed = sm.data.stream(source, map_options):load_state_dict(saved_map)
    local second = resumed()
    assert(second[1] == 6 and second[2] == 8)
    local last = resumed()
    assert(last[1] == 10 and resumed() == nil)
    local wrong_map = sm.data.stream(source, {
        batch_size = 2, map_id = "triple-v1", map = function(item) return item * 3 end })
    check.fails("stream mapping mismatch", function() wrong_map:load_state_dict(saved_map) end)
    check.fails("stream map requires", function()
        sm.data.stream(source, { map = function(item) return item end })
    end)
    check.fails("stream map requires", function()
        sm.data.stream(source, { map_id = "missing-map", map = false })
    end)
    local nil_map = sm.data.stream(source, {
        batch_size = 1, map_id = "nil-v1", map = function() return nil end })
    check.fails("non-nil", function() nil_map:next() end)
    assert(nil_map:state_dict().position == 0)
    local fail_map = true
    local rollback_map = sm.data.stream(source, {
        batch_size = 2, map_id = "rollback-v1", map = function(item)
            if fail_map and item == 2 then error("map failed") end
            return item + 1
        end })
    check.fails("map failed", function() rollback_map:next() end)
    assert(rollback_map:state_dict().position == 0)
    fail_map = false
    local recovered = rollback_map()
    assert(recovered[1] == 2 and recovered[2] == 3)
end

local a, b, checkpoint_path = os.tmpname(), os.tmpname(), os.tmpname()
local function write(path, text)
    local file = assert(io.open(path, "wb"))
    assert(file:write(text))
    assert(file:close())
end
local opened = {}
local function lines(path, file_options)
    local file = sm.data.lines(path, file_options)
    opened[#opened + 1] = file
    return file
end
local ok, failure = pcall(function()
    local content = "alpha\n\n" .. string.rep("x", 65536) .. "\nomega"
    write(a, content)
    write(b, content)
    local reader = lines(a)
    assert(reader:fingerprint() == "lines-v1:polynomial-257-65599:" .. identify(content))
    local loader = sm.data.stream(reader, { batch_size = 2 })
    local first = loader()
    assert(first[1] == "alpha" and first[2] == "")
    local resume = sm.data.stream(lines(b), { batch_size = 2 }):load_state_dict(loader:state_dict())
    local rest = resume()
    assert(#rest[1] == 65536 and rest[2] == "omega" and resume() == nil)
    local invalid = loader:state_dict()
    invalid.cursor = 3
    check.fails("not a record boundary", function() loader:load_state_dict(invalid) end)
    assert(#loader()[1] == 65536)

    local external = lines(a, { fingerprint = "immutable-source-v1" })
    assert(external:fingerprint() == ("lines-v1:external:%d:immutable-source-v1"):format(#content))
    write(b, content:sub(1, 20) .. "y" .. content:sub(22))
    local wrong = sm.data.stream(lines(b), { batch_size = 2 })
    check.fails("fingerprint mismatch", function() wrong:load_state_dict(loader:state_dict()) end)
    assert(wrong:state_dict().position == 0)
    sm.checkpoint.save(checkpoint_path, { weight = sm.ones({ 1 }), stream = loader }, { overwrite = true })
    local weight = sm.zeros({ 1 })
    check.fails("stream dataset fingerprint mismatch", function()
        sm.checkpoint.load(checkpoint_path, { weight = weight, stream = wrong })
    end)
    assert(weight:get(1) == 0 and weight:version() == 0 and wrong:state_dict().position == 0)
    external:close()
    external:close()
    check.fails("closed", function() external:read(0) end)
end)
for _, reader in ipairs(opened) do reader:close() end
os.remove(a)
os.remove(b)
os.remove(checkpoint_path)
assert(ok, failure)
do
    local reset_path = os.tmpname()
    write(reset_path, "one\ntwo\nthree\nfour\n")
    local reset_source = sm.data.lines(reset_path)
    local loader = sm.data.stream(reset_source, { batch_size = 2 })
    local first_batch = loader()
    assert(first_batch[1] == "one" and first_batch[2] == "two")
    assert(loader:reset() == loader and loader:state_dict().position == 0)
    local repeated = loader()
    assert(repeated[1] == first_batch[1] and repeated[2] == first_batch[2])
    assert(loader:reset() == loader)
    while loader() ~= nil do end
    assert(loader:state_dict().exhausted)
    assert(loader:reset() == loader and loader:state_dict().position == 0 and not loader:state_dict().exhausted)
    assert(loader()[1] == "one")
    reset_source:close()
    os.remove(reset_path)
end
print("PASS stream cursor snapshots, partial batches, reset, rollback, line offsets, relocation, and content identity")
