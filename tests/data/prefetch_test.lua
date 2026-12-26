-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local check = require("tests.check")

local map = "tests.data.prefetch_mapper"
local function source(mode, path)
    return { size = 6, fingerprint = function() return "prefetch-fixture-v1" end,
        get_batch = function(_, indices)
            local i = indices[1]
            return { i, i * 2 }, mode and mode(i) or nil, path
        end }
end

local opts = { map = map, workers = 2, timeout_ms = 10000 }
local marker = os.tmpname()
os.remove(marker)
local original = sm.data.batches(source(function(i)
    if i == 1 then return "wait" end
    if i == 2 then return "signal" end
end, marker))
local loader = sm.data.prefetch(original, opts)
local batch, hole, pid1 = loader()
check.tensor(batch, { 2 }, { 1, 2 })
assert(hole == nil and original:state_dict().position == 3 and loader:state_dict().source.position == 1)
local next_batch, _, pid2 = loader()
check.tensor(next_batch, { 2 }, { 2, 4 })
assert(pid1 ~= pid2, "expected two independent LuaJIT workers")
os.remove(marker)
local saved = loader:state_dict()
loader:load_state_dict(saved)
assert(ffi.C.kill(pid1, 0) == -1 and ffi.C.kill(pid2, 0) == -1, "restore must reap old workers")
check.tensor(loader(), { 2 }, { 3, 6 })
local restored = sm.data.prefetch(sm.data.batches(source()), { map = map, workers = 1, timeout_ms = 10000 })
restored:load_state_dict(saved)
for i = 3, 6 do check.tensor(restored(), { 2 }, { i, 2 * i }) end
assert(restored() == nil and restored:state_dict().source.position == 6)
local finished = restored:state_dict()
restored:load_state_dict(finished)
assert(restored() == nil)
restored:close()
loader:close()
loader:close()
check.fails("closed", function() loader:next() end)

local path = os.tmpname()
os.remove(path)
local read = sm.data.prefetch(sm.data.batches(source(function(i) return i == 2 and "read" or nil end, path)), opts)
check.tensor(read(), { 2 }, { 1, 2 })
check.fails("No such file", function() read() end)
assert(read:state_dict().source.position == 1)
local file = assert(io.open(path, "wb"))
local contents = string.rep("worker sample\0", 16000)
assert(file:write(contents))
assert(file:close())
assert(read() == contents)
check.tensor(read(), { 2 }, { 3, 6 })
read:close()
local bounded = sm.data.prefetch(sm.data.batches(source(function() return "read" end, path)),
    { map = map, max_batch_bytes = 1024, timeout_ms = 10000 })
check.fails("prefetch message exceeds max_batch_bytes", function() bounded() end)
assert(bounded:state_dict().source.position == 0)
bounded:close()
os.remove(path)

local timed = sm.data.prefetch(sm.data.batches(source(function() return "wait" end, path)),
    { map = map, timeout_ms = 200 })
check.fails("prefetch worker timed out", function() timed() end)
assert(timed:state_dict().source.position == 0)
timed:close()

local crashed = sm.data.prefetch(sm.data.batches(source(function() return "crash" end)), opts)
check.fails("worker exited", function() crashed() end)
assert(crashed:state_dict().source.position == 0)
crashed:close()

local checkpoint = os.tmpname()
local first = sm.data.prefetch(sm.data.batches(source()), opts)
check.tensor(first(), { 2 }, { 1, 2 })
sm.checkpoint.save(checkpoint, { data = first }, { overwrite = true })
assert(first:state_dict().source.position == 1)
local distinct = sm.data.prefetch(sm.data.batches(source()), { map = map, map_id = "another-mapping" })
check.fails("prefetch mapping settings mismatch", function() sm.checkpoint.load(checkpoint, { data = distinct }) end)
assert(distinct:state_dict().source.position == 0)
os.remove(checkpoint)
first:close()
distinct:close()

do
    local resettable = sm.data.prefetch(sm.data.batches(source()), { map = map, workers = 1, timeout_ms = 10000 })
    check.tensor(resettable(), { 2 }, { 1, 2 })
    assert(resettable:state_dict().source.position == 1)
    resettable:reset()
    local initial = resettable:state_dict()
    assert(initial.source.position == 0 and not initial.finished)
    check.tensor(resettable(), { 2 }, { 1, 2 })
    for i = 2, 6 do check.tensor(resettable(), { 2 }, { i, 2 * i }) end
    assert(resettable() == nil)
    resettable:reset()
    check.tensor(resettable(), { 2 }, { 1, 2 })
    resettable:close()
    check.fails("closed", function() resettable:reset() end)
end

print("PASS independent prefetch workers, FIFO output, consumed cursor, restore, reset, large messages, retry, and shutdown")
