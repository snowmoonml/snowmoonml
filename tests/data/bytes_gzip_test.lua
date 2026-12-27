-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local files = require("snowmoon.core.checkpoint_file")

local base = os.tmpname()
os.remove(base)
local plain, gz = base .. ".bin", base .. ".bin.gz"
local content = "0123456789abcdefghijklmnopqrstuvwxyz"
files.with_file(plain, "wb", function(file) return file:write(content) end)
assert(os.execute("gzip -c '" .. plain .. "' > '" .. gz .. "'") == 0)
local ok, failure = pcall(function()
    local source = sm.data.bytes(gz, { chunk_size = 8 })
    assert(source:fingerprint():match("^bytes%-gzip%-v1:chunk_size=8:size=36:"))
    local rows, cursor = {}, 0
    while true do
        local row, next_cursor = source:read(cursor)
        if row == nil then break end
        rows[#rows + 1] = row
        cursor = next_cursor
    end
    assert(table.concat(rows) == content and #rows == 5 and cursor == 36)
    check.fails("not a chunk boundary", function() source:validate_cursor(3) end)
    source:validate_cursor(8)
    assert(source:read(8) == string.sub(content, 9, 16))
    assert(source:read(32) == string.sub(content, 33, 36))
    local partial = sm.data.bytes(gz, { chunk_size = 8, drop_last = true })
    local chunks = {}
    cursor = 0
    while true do
        local row, next_cursor = partial:read(cursor)
        if row == nil then break end
        chunks[#chunks + 1] = row
        cursor = next_cursor
    end
    assert(table.concat(chunks) == content:sub(1, 32))
    source:close()
    partial:close()
    check.fails("byte source is closed", function() source:read(0) end)
    local external = sm.data.bytes(gz, { chunk_size = 8, fingerprint = "fixture" })
    assert(external:fingerprint():match("external:36:fixture$"))
    external:close()
    local raw = files.with_file(gz, "rb", function(file) return file:read("*a") end)
    files.with_file(base .. ".truncated.gz", "wb", function(file) return file:write(raw:sub(1, #raw - 4)) end)
    check.fails("gzip", function() sm.data.bytes(base .. ".truncated.gz", { chunk_size = 8 }) end)
    local plain_bytes = files.with_file(plain, "rb", function(file) return file:read("*a") end)
    assert(plain_bytes == content)
end)
for _, path in ipairs({ plain, gz, base .. ".truncated.gz" }) do os.remove(path) end
if not ok then error(failure, 0) end
print("PASS gzip byte source: chunks, cursors, drop_last, fingerprints, truncation, and validation")
