-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function source(size, identity)
    return { size = size, fingerprint = function() return identity end,
        get_batch = function(_, indices) return table.concat(indices, ","), nil, #indices end }
end

local data = source(5, "sample-set-v1")
local iterator = sm.data.batches(data, { batch_size = 2 })
local labels, extra, count = iterator()
assert(labels == "1,2" and extra == nil and count == 2)
assert(iterator:next() == "3,4" and iterator() == "5" and iterator() == nil and iterator() == nil)
assert(iterator:state_dict().position == 5)
assert(sm.data.batches(source(0))() == nil)

local drop = sm.data.batches(data, { batch_size = 2, drop_last = true })
local emitted = {}
for batch in drop do emitted[#emitted + 1] = batch end
assert(table.concat(emitted, " ") == "1,2 3,4" and drop:state_dict().position == 4)
assert(sm.data.batches(data, { batch_size = 6, drop_last = true })() == nil)

local options = { batch_size = 2, seed = 1730 }
local shuffled = sm.data.batches(data, options)
assert(shuffled() == "3,4")
local saved = shuffled:state_dict()
local fresh = sm.data.batches(data, options)
fresh:load_state_dict(saved)
assert(fresh() == shuffled() and fresh() == shuffled() and fresh() == nil and shuffled() == nil)
fresh:load_state_dict(shuffled:state_dict())
assert(fresh() == nil)
assert(shuffled:state_dict().position == 5 and saved.position == 2)

local calls, failing = 0, true
data.get_batch = function(_, indices)
    calls = calls + 1
    if failing then error("injected data read failure") end
    return table.concat(indices, ",")
end
local retry = sm.data.batches(data, options)
retry:load_state_dict(saved)
assert(calls == 0)
check.fails("injected data read failure", function() retry() end)
assert(retry:state_dict().position == 2 and calls == 1)
failing = false
assert(retry() == sm.data.batches(data, options):load_state_dict(saved)())

local empty_result = source(1, "bad-source")
empty_result.get_batch = function() return nil end
local invalid = sm.data.batches(empty_result)
check.fails("get_batch must return a non-nil batch", function() invalid() end)
assert(invalid:state_dict().position == 0)

check.fails("dataset fingerprint mismatch", function()
    sm.data.batches(source(5, "different"), options):load_state_dict(saved)
end)
check.fails("batch settings mismatch", function()
    sm.data.batches(data, { batch_size = 3, seed = 1730 }):load_state_dict(saved)
end)
check.fails("batch settings mismatch", function()
    sm.data.batches(data, { batch_size = 2, seed = 1731 }):load_state_dict(saved)
end)
check.fails("batch settings mismatch", function()
    sm.data.batches(data, { batch_size = 2, seed = 1730, drop_last = true }):load_state_dict(saved)
end)
check.fails("batch settings mismatch", function()
    sm.data.batches(source(6, "sample-set-v1"), options):load_state_dict(saved)
end)
saved.position = 1
check.fails("invalid batch checkpoint position", function() fresh:load_state_dict(saved) end)
saved.position = 6
check.fails("invalid batch checkpoint position", function() fresh:load_state_dict(saved) end)
assert(fresh() == nil and fresh:state_dict().position == 5)
local unidentified = sm.data.batches(source(1))
assert(unidentified() == "1")
check.fails("dataset fingerprint must be a nonempty string", function() unidentified:state_dict() end)

local path = os.tmpname()
local ok, problem = pcall(function()
    sm.checkpoint.save(path, { data = shuffled, weight = sm.ones({ 1 }) }, { overwrite = true })
    local changed = sm.data.batches(source(5, "different"), options)
    local destination = sm.zeros({ 1 })
    check.fails("dataset fingerprint mismatch", function()
        sm.checkpoint.load(path, { data = changed, weight = destination })
    end)
    assert(destination:get(1) == 0 and changed:state_dict().position == 0)
end)
os.remove(path)
assert(ok, problem)
do
    local reset_iter = sm.data.batches(data, { batch_size = 2 })
    assert(reset_iter() == "1,2")
    assert(reset_iter:reset() == reset_iter and reset_iter:state_dict().position == 0)
    assert(reset_iter() == "1,2" and reset_iter() == "3,4" and reset_iter() == "5" and reset_iter() == nil)
    assert(reset_iter:reset() == reset_iter and reset_iter() == "1,2")
    local reset_shuffled = sm.data.batches(data, options)
    local first = reset_shuffled()
    assert(reset_shuffled:reset() == reset_shuffled and reset_shuffled:state_dict().position == 0)
    assert(reset_shuffled() == first)
end
print("PASS batch ordering, partial batches, retry, reset, resume, and checkpoint compatibility")
