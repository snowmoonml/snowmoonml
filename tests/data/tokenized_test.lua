-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local tokenizer = { vocab = { a = 1, b = 2, c = 3 } }
function tokenizer:state_dict()
    return { kind = "test", format = 1, vocab = { a = 1, b = 2, c = 3 } }
end
function tokenizer:encode(text)
    local result = {}
    for index = 1, #text do
        local id = self.vocab[text:sub(index, index)]
        assert(id, "unsupported test token")
        result[#result + 1] = id
    end
    return result
end

local records = { "ab", "cab", "a", "bc", "abc" }
local calls, closed = 0, 0
local source = {}
function source:fingerprint() return "tokenized-fixture-v1" end
function source:initial_cursor() return { index = 0 } end
function source:validate_cursor(cursor)
    assert(type(cursor) == "table" and type(cursor.index) == "number"
        and cursor.index >= 0 and cursor.index <= #records and cursor.index % 1 == 0,
        "bad tokenized fixture cursor")
end
function source:read(cursor)
    calls = calls + 1
    local index = cursor.index + 1
    if index > #records then return nil end
    cursor.index = index
    return records[index], cursor
end
function source:close() closed = closed + 1 end

local tokenized = sm.data.tokenized(source, { tokenizer = tokenizer, max_length = 2 })
assert(tokenized:fingerprint():find("tokenized-v1:max_length=2:dtype=int64:bos=none:eos=none:tokenizer=", 1, true) == 1)
local function walk(s)
    local output, cursor = {}, s:initial_cursor()
    while true do
        local value, next_cursor = s:read(cursor)
        if value == nil then break end
        output[#output + 1] = value
        cursor = next_cursor
    end
    return output
end
local function flat(value)
    local items = {}
    for index, item in ipairs(value:to_table({ flat = true })) do items[index] = tostring(tonumber(item)) end
    return table.concat(items, ",")
end

local values = walk(tokenized)
assert(#values == #records)
assert(values[1]:dtype() == "int64" and values[1]:shape()[1] == 2)
assert(flat(values[1]) == "1,2")
assert(flat(values[2]) == "3,1")
assert(flat(values[3]) == "1")
assert(flat(values[5]) == "1,2")
local full = walk(sm.data.tokenized(source, { tokenizer = tokenizer, dtype = "int32" }))
assert(full[1]:dtype() == "int32" and full[1]:shape()[1] == 2)
assert(full[2]:shape()[1] == 3)

local special = sm.data.tokenized(source, { tokenizer = tokenizer, max_length = 3, bos_id = 9, eos_id = 8 })
local special_values = walk(special)
assert(flat(special_values[1]) == "9,1,2")
assert(flat(special_values[2]) == "9,3,1")
assert(flat(special_values[3]) == "9,1,8")
assert(flat(special_values[4]) == "9,2,3")
assert(flat(special_values[5]) == "9,1,2")
local special_wide = walk(sm.data.tokenized(source, { tokenizer = tokenizer, bos_id = 9, eos_id = 8 }))
assert(flat(special_wide[2]) == "9,3,1,2,8")
assert(sm.data.tokenized(source, { tokenizer = tokenizer, bos_id = 9 }):fingerprint()
    ~= sm.data.tokenized(source, { tokenizer = tokenizer, bos_id = 10 }):fingerprint())
check.fails("tokenized source bos_id", function()
    sm.data.tokenized(source, { tokenizer = tokenizer, bos_id = -1 })
end)
check.fails("tokenized source eos_id", function()
    sm.data.tokenized(source, { tokenizer = tokenizer, eos_id = 1.5 })
end)

local skip_long = walk(sm.data.tokenized(source, { tokenizer = tokenizer, max_length = 2, skip_long = true }))
assert(#skip_long == 3)
assert(flat(skip_long[1]) == "1,2" and flat(skip_long[2]) == "1" and flat(skip_long[3]) == "2,3")
local skip_special = walk(sm.data.tokenized(source, { tokenizer = tokenizer, max_length = 2,
    skip_long = true, bos_id = 9 }))
assert(#skip_special == 1 and flat(skip_special[1]) == "9,1")
assert(sm.data.tokenized(source, { tokenizer = tokenizer, max_length = 2, skip_long = true }):fingerprint()
    ~= sm.data.tokenized(source, { tokenizer = tokenizer, max_length = 2 }):fingerprint())
check.fails("skip_long requires max_length", function()
    sm.data.tokenized(source, { tokenizer = tokenizer, skip_long = true })
end)
check.fails("skip_long must be a boolean", function()
    sm.data.tokenized(source, { tokenizer = tokenizer, max_length = 2, skip_long = 1 })
end)

local left_cut = walk(sm.data.tokenized(source, { tokenizer = tokenizer, max_length = 2,
    truncation_side = "left" }))
assert(#left_cut == 5)
assert(flat(left_cut[1]) == "1,2")
assert(flat(left_cut[2]) == "1,2")
assert(flat(left_cut[3]) == "1")
assert(flat(left_cut[4]) == "2,3")
assert(flat(left_cut[5]) == "2,3")
assert(sm.data.tokenized(source, { tokenizer = tokenizer, max_length = 2, truncation_side = "left" }):fingerprint()
    ~= sm.data.tokenized(source, { tokenizer = tokenizer, max_length = 2 }):fingerprint())
check.fails("truncation_side must be", function()
    sm.data.tokenized(source, { tokenizer = tokenizer, truncation_side = "middle" })
end)

local loader_options = {
    batch_size = 2, collate_id = "tokenized-pad-v1",
    collate = function(batch) return sm.data.pad_sequence(batch, { padding_value = 0 }) end,
}
local loader = sm.data.stream(sm.data.tokenized(source, { tokenizer = tokenizer, max_length = 2 }), loader_options)
local first = loader()
assert(first:shape()[1] == 2 and first:shape()[2] == 2)
assert(flat(first) == "1,2,3,1")
local saved = loader:state_dict()
local resumed = sm.data.stream(sm.data.tokenized(source, { tokenizer = tokenizer, max_length = 2 }), loader_options)
    :load_state_dict(saved)
local second = resumed()
assert(second:shape()[1] == 2 and second:shape()[2] == 2 and flat(second) == "1,0,2,3")
local third = resumed()
assert(third:shape()[1] == 1 and third:shape()[2] == 2 and flat(third) == "1,2")
assert(resumed() == nil)

local different_tokenizer = { vocab = tokenizer.vocab }
function different_tokenizer:state_dict()
    return { kind = "test", format = 1, vocab = { a = 1, b = 2, c = 4 } }
end
function different_tokenizer:encode(text) return tokenizer.encode(different_tokenizer, text) end
local wrong = sm.data.stream(sm.data.tokenized(source, { tokenizer = different_tokenizer, max_length = 2 }), loader_options)
check.fails("stream dataset fingerprint mismatch", function() wrong:load_state_dict(saved) end)
local wrong_length = sm.data.stream(sm.data.tokenized(source, { tokenizer = tokenizer, max_length = 3 }), loader_options)
check.fails("stream dataset fingerprint mismatch", function() wrong_length:load_state_dict(saved) end)

local direct = sm.data.tokenized(source, { tokenizer = tokenizer })
local cursor = direct:initial_cursor()
local value, next_cursor = direct:read(cursor)
assert(value:shape()[1] == 2)
check.fails("unknown tokenized source cursor field", function()
    direct:validate_cursor({ version = 1, source = next_cursor.source, extra = true })
end)
check.fails("bad tokenized fixture cursor", function()
    direct:validate_cursor({ version = 1, source = { index = 99 } })
end)
check.fails("tokenized source option", function()
    sm.data.tokenized(source, { tokenizer = tokenizer, extra = true })
end)
check.fails("tokenized source max_length", function()
    sm.data.tokenized(source, { tokenizer = tokenizer, max_length = 0 })
end)
check.fails("tokenized source dtype", function()
    sm.data.tokenized(source, { tokenizer = tokenizer, dtype = "float32" })
end)
check.fails("tokenizer must implement", function()
    sm.data.tokenized(source, { tokenizer = {} })
end)

local invalid_source = {}
function invalid_source:fingerprint() return "tokenized-invalid-v1" end
function invalid_source:initial_cursor() return 0 end
function invalid_source:read(offset)
    if offset == 0 then return 42, 1 end
    return nil
end
local invalid_loader = sm.data.stream(sm.data.tokenized(invalid_source, { tokenizer = tokenizer }), { batch_size = 1 })
check.fails("expects string records", function() invalid_loader:next() end)
assert(invalid_loader:state_dict().position == 0)

local failing = {}
function failing:fingerprint() return "tokenized-fail-v1" end
function failing:initial_cursor() return 0 end
function failing:read(offset)
    if offset == 1 then error("tokenize read failed") end
    if offset >= #records then return nil end
    return records[offset + 1], offset + 1
end
local failing_loader = sm.data.stream(sm.data.tokenized(failing, { tokenizer = tokenizer }), { batch_size = 1 })
assert(failing_loader() ~= nil)
check.fails("tokenize read failed", function() failing_loader:next() end)
assert(failing_loader:state_dict().position == 1)

local empty = {}
function empty:fingerprint() return "tokenized-empty-v1" end
function empty:initial_cursor() return 0 end
function empty:read() return nil end
assert(sm.data.stream(sm.data.tokenized(empty, { tokenizer = tokenizer }))() == nil)

tokenized:close()
tokenized:close()
assert(closed == 1)
check.fails("tokenized source is closed", function() tokenized:read({ version = 1, source = { index = 0 } }) end)

print("PASS tokenized source encoding, truncation, stream resume, validation, and errors")
