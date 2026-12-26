-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local a = sm.tensor({ 1, 2 }, { 2 })
local b = sm.tensor({ 3, 4, 5 }, { 3 })
local right, lengths = sm.data.pad_sequence({ a, b }, { padding_value = 0, return_lengths = true })
check.tensor(right, { 2, 3 }, { 1, 2, 0, 3, 4, 5 })
check.tensor(lengths, { 2 }, { 2, 3 })
local left = sm.data.pad_sequence({ a, b }, { padding_value = 0, padding_side = "left" })
check.tensor(left, { 2, 3 }, { 0, 1, 2, 3, 4, 5 })
check.fails("padding_side must be", function() sm.data.pad_sequence({ a }, { padding_side = "center" }) end)
local masked_pad, pad_mask = sm.data.pad_sequence({ a, b }, { padding_value = 0, return_mask = true })
check.tensor(masked_pad, { 2, 3 }, { 1, 2, 0, 3, 4, 5 })
assert(pad_mask:dtype() == "bool" and pad_mask:shape()[1] == 2 and pad_mask:shape()[2] == 3)
assert(pad_mask:get(1, 1) and pad_mask:get(1, 2) and not pad_mask:get(1, 3))
assert(pad_mask:get(2, 1) and pad_mask:get(2, 2) and pad_mask:get(2, 3))
local combined_pad, combined_lengths, combined_mask = sm.data.pad_sequence({ a, b }, {
    padding_value = 0, return_lengths = true, return_mask = true })
assert(combined_lengths:get(2) == 3 and combined_mask:get(2, 3))
check.fails("return_lengths must be a boolean", function() sm.data.pad_sequence({ a }, { return_lengths = 1 }) end)
check.fails("return_mask must be a boolean", function() sm.data.pad_sequence({ a }, { return_mask = 1 }) end)

local packed, packed_lengths = sm.data.pack_sequences({ a, b }, { length = 2, padding_value = 0,
    return_lengths = true })
check.tensor(packed, { 3, 2 }, { 1, 2, 3, 4, 5, 0 })
check.tensor(packed_lengths, { 3 }, { 2, 2, 1 })
local empty, empty_lengths = sm.data.pack_sequences({ sm.tensor({}, { 0 }) }, { length = 2 })
assert(empty:shape()[1] == 0 and empty:shape()[2] == 2)
local empty_rows, empty_row_lengths = sm.data.pack_sequences({ sm.tensor({}, { 0 }) }, { length = 2, return_lengths = true })
assert(empty_rows:shape()[1] == 0 and empty_row_lengths:shape()[1] == 0)
local masked_pack, pack_mask = sm.data.pack_sequences({ a, b }, { length = 2, padding_value = 0,
    return_mask = true })
check.tensor(masked_pack, { 3, 2 }, { 1, 2, 3, 4, 5, 0 })
assert(pack_mask:dtype() == "bool" and pack_mask:get(1, 1) and pack_mask:get(2, 2))
assert(not pack_mask:get(3, 2) and pack_mask:get(3, 1))
local both_pack, both_lengths, both_mask = sm.data.pack_sequences({ a, b }, { length = 2,
    return_lengths = true, return_mask = true })
assert(both_lengths:get(3) == 1 and both_mask:get(3, 1))
check.fails("return_lengths must be a boolean", function()
    sm.data.pack_sequences({ a }, { length = 2, return_lengths = "yes" })
end)
check.fails("return_mask must be a boolean", function()
    sm.data.pack_sequences({ a }, { length = 2, return_mask = "yes" })
end)

local path = os.tmpname()
local function write(text)
    local file = assert(io.open(path, "wb"))
    assert(file:write(text))
    assert(file:close())
end
write("a\n# comment\nb\n")
local lines = sm.data.lines(path, { comment = "#" })
assert(lines:read(0) == "a")
local _, next_cursor = lines:read(0)
assert(lines:read(next_cursor) == "b")
lines:close()
check.fails("comment must be a single", function() sm.data.lines(path, { comment = "##" }) end)
write('1\n# ignored\n2\n')
local jl = sm.data.jsonl(path, { comment = "#" })
local c = jl:initial_cursor()
local v1, c1 = jl:read(c)
local v2 = jl:read(c1)
assert(v1 == 1 and v2 == 2)
jl:close()
check.fails("comment must be a single", function() sm.data.jsonl(path, { comment = "" }) end)
write('a,b\n1,2\n3,4,5\n')
local csv = sm.data.csv(path, { header = true, max_columns = 2 })
local rows, cc = {}, csv:initial_cursor()
local r1, c1 = csv:read(cc)
assert(#r1 == 2 and r1[1] == "1")
local ok, err = pcall(function() csv:read(c1) end)
assert(not ok and tostring(err):find("exceeds max_columns", 1, true))
csv:close()
check.fails("max_columns must be a positive", function() sm.data.csv(path, { max_columns = 0 }) end)

local tokenizer = {}
function tokenizer:state_dict() return { kind = "empty-test", format = 1 } end
function tokenizer:encode(text)
    local result = {}
    if text ~= "" then result[1] = 1 end
    return result
end
local records = { "", "a", "" }
local source = {}
function source:fingerprint() return "skip-empty-v1" end
function source:initial_cursor() return 0 end
function source:read(offset)
    if offset >= #records then return nil end
    return records[offset + 1], offset + 1
end
local tokenized = sm.data.tokenized(source, { tokenizer = tokenizer, skip_empty = true })
local output, cursor = {}, tokenized:initial_cursor()
while true do
    local item, next_cursor = tokenized:read(cursor)
    if item == nil then break end
    output[#output + 1] = item
    cursor = next_cursor
end
assert(#output == 1 and output[1]:shape()[1] == 1 and output[1]:dtype() == "int64")
check.fails("skip_empty must be a boolean", function()
    sm.data.tokenized(source, { tokenizer = tokenizer, skip_empty = 1 })
end)
write('# ignored\na,b\n  x  ," y "\n# mid\n 1 , 2 \n')
local csv_extra = sm.data.csv(path, { header = true, trim_whitespace = true, comment = "#" })
assert(csv_extra:header()[1] == "a" and csv_extra:header()[2] == "b")
local r, c = {}, csv_extra:initial_cursor()
local row1, c1 = csv_extra:read(c)
assert(row1[1] == "x" and row1[2] == " y ")
local row2 = csv_extra:read(c1)
assert(row2[1] == "1" and row2[2] == "2")
csv_extra:close()
check.fails("trim_whitespace must be a boolean", function() sm.data.csv(path, { trim_whitespace = 1 }) end)
check.fails("comment must be a single", function() sm.data.csv(path, { comment = "##" }) end)
os.remove(path)
do
    local long = sm.tensor({ 1, 2, 3, 4 }, { 4 })
    local short = sm.tensor({ 5, 6 }, { 2 })
    local right = sm.data.pad_sequence({ long, short }, {
        max_length = 3, padding_value = 0, return_lengths = true, return_mask = true,
    })
    local _, right_lengths, right_mask = sm.data.pad_sequence({ long, short }, {
        max_length = 3, padding_value = 0, return_lengths = true, return_mask = true,
    })
    check.tensor(right, { 2, 3 }, { 1, 2, 3, 5, 6, 0 }, 0)
    check.tensor(right_lengths, { 2 }, { 3, 2 }, 0)
    check.tensor(right_mask, { 2, 3 }, { true, true, true, true, true, false }, 0)
    local left_trunc = sm.data.pad_sequence({ long, short }, {
        max_length = 3, truncation_side = "left", padding_side = "left", padding_value = 0,
    })
    check.tensor(left_trunc, { 2, 3 }, { 2, 3, 4, 0, 5, 6 }, 0)
    local multiple = sm.data.pad_sequence({ long, short }, { max_length = 3, pad_to_multiple_of = 2, padding_value = 0 })
    assert(multiple:shape()[1] == 2 and multiple:shape()[2] == 4)
    check.tensor(multiple, { 2, 4 }, { 1, 2, 3, 0, 5, 6, 0, 0 }, 0)
    local capped = sm.data.pad_sequence({ short }, { max_length = 8 })
    assert(capped:shape()[2] == 2)
    check.fails("max_length must be a positive exact integer", function()
        sm.data.pad_sequence({ long }, { max_length = 0 })
    end)
    check.fails("truncation_side must be 'right' or 'left'", function()
        sm.data.pad_sequence({ long }, { truncation_side = "center" })
    end)
end
do
    local tokenizer = {}
    function tokenizer:state_dict() return { kind = "special-test", format = 1 } end
    function tokenizer:encode(text, options)
        local ids = {}
        if options == nil or options.add_special_tokens ~= false then ids[#ids + 1] = 9 end
        if text ~= "" then ids[#ids + 1] = 1 end
        return ids
    end
    local source = sm.data.array({ "a" })
    local with_special = sm.data.tokenized(source, { tokenizer = tokenizer })
    local first = with_special:read(with_special:initial_cursor())
    check.tensor(first, { 2 }, { 9, 1 }, 0)
    local without_special = sm.data.tokenized(source, { tokenizer = tokenizer, add_special_tokens = false })
    local raw = without_special:read(without_special:initial_cursor())
    check.tensor(raw, { 1 }, { 1 }, 0)
    assert(without_special:fingerprint():find(":add_special_tokens=0:", 1, true) ~= nil)
    assert(with_special:fingerprint():find(":add_special_tokens=0:", 1, true) == nil)
    check.fails("add_special_tokens must be a boolean", function()
        sm.data.tokenized(source, { tokenizer = tokenizer, add_special_tokens = 1 })
    end)
end
print("PASS padding_side/return_lengths/truncation, source comments, CSV options, tokenized special control, and skip_empty")
