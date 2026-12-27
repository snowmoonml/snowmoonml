-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local function octal(value, width)
    assert(value >= 0 and value % 1 == 0)
    return string.format("%0" .. (width - 1) .. "o", value) .. "\0"
end

local function padded(content, block)
    local remainder = #content % block
    if remainder == 0 then return content end
    return content .. string.rep("\0", block - remainder)
end

local function tar_header(name, size, typeflag)
    local header = name .. string.rep("\0", 100 - #name)
        .. octal(420, 8) .. octal(0, 8) .. octal(0, 8) .. octal(size, 12)
        .. octal(0, 12) .. string.rep(" ", 8) .. (typeflag or "0")
        .. string.rep("\0", 100) .. "ustar\0" .. "00"
        .. string.rep("\0", 32) .. string.rep("\0", 32)
        .. octal(0, 8) .. octal(0, 8) .. string.rep("\0", 155) .. string.rep("\0", 12)
    assert(#header == 512)
    local sum = 0
    for index = 1, #header do sum = sum + header:byte(index) end
    local checksum = string.format("%06o\0 ", sum)
    return header:sub(1, 148) .. checksum .. header:sub(157)
end

local function write_tar(path, entries)
    local parts = {}
    for _, entry in ipairs(entries) do
        if entry.pax then
            local content = entry.pax
            parts[#parts + 1] = tar_header(entry.name or "PaxHeader", #content, "x")
            parts[#parts + 1] = padded(content, 512)
        elseif entry.raw_header then
            parts[#parts + 1] = entry.raw_header
            parts[#parts + 1] = padded(entry.content or "", 512)
        else
            local content = entry.content or ""
            parts[#parts + 1] = tar_header(entry.name, entry.size or #content, entry.typeflag)
            parts[#parts + 1] = padded(content, 512)
        end
    end
    parts[#parts + 1] = string.rep("\0", 1024)
    local file = assert(io.open(path, "wb"))
    assert(file:write(table.concat(parts)))
    assert(file:close())
end

local function write(path, content)
    local file = assert(io.open(path, "wb"))
    assert(file:write(content))
    assert(file:close())
end

local shard1, shard2, relocated1, relocated2 = os.tmpname(), os.tmpname(), os.tmpname(), os.tmpname()
local extra, pair_shard = os.tmpname(), os.tmpname()
local ok, failure = pcall(function()
    write_tar(shard1, {
        { name = "000001.txt", content = "hello" },
        { name = "000001.json", content = '{"a":1}' },
        { name = "000002.txt", content = "world" },
    })
    write_tar(shard2, {
        { name = "000002.json", content = '{"b":2}' },
        { name = "000003.txt", content = "third" },
    })
    write_tar(pair_shard, {
        { name = "000001.txt", content = "hello" },
        { name = "000001.json", content = '{"a":1}' },
        { name = "000002.txt", content = "world" },
        { name = "000002.json", content = '{"b":2}' },
    })
    write_tar(relocated1, {
        { name = "000001.txt", content = "hello" },
        { name = "000001.json", content = '{"a":1}' },
        { name = "000002.txt", content = "world" },
    })
    write_tar(relocated2, {
        { name = "000002.json", content = '{"b":2}' },
        { name = "000003.txt", content = "third" },
    })
    local source = sm.data.webdataset({ shard1, shard2 })
    local fingerprint = source:fingerprint()
    assert(fingerprint:match("^webdataset%-v1:shards=2:") ~= nil)
    assert(source:initial_cursor() == 0)
    local first, next_cursor = source:read(0)
    assert(first.__key__ == "000001" and first.txt == "hello" and first.json == '{"a":1}')
    assert(next_cursor == 1)
    local second = source:read(1)
    assert(second.__key__ == "000002" and second.txt == "world" and second.json == '{"b":2}')
    local third = source:read(2)
    assert(third.__key__ == "000003" and third.txt == "third" and third.json == nil)
    assert(source:read(3) == nil)
    check.fails("invalid WebDataset cursor", function() source:read(-1) end)
    check.fails("invalid WebDataset cursor", function() source:validate_cursor(4) end)
    source:close()
    check.fails("WebDataset source is closed", function() source:read(0) end)
    source:close()

    local gz = os.tmpname()
    assert(os.execute("gzip -c '" .. shard1 .. "' > '" .. gz .. "'") == 0)
    local compressed = sm.data.webdataset(gz)
    local compressed_sample = compressed:read(0)
    assert(compressed_sample.__key__ == "000001" and compressed_sample.txt == "hello"
        and compressed_sample.json == '{"a":1}')
    assert(compressed:read(1).txt == "world" and compressed:read(2) == nil)
    local compressed_fields = sm.data.webdataset(gz, { fields = { "txt" } })
    assert(compressed_fields:read(0).txt == "hello" and compressed_fields:read(1).txt == "world"
        and compressed_fields:read(0).json == nil)
    compressed_fields:close()
    compressed:close()
    local truncated_gz = os.tmpname()
    local content_gz = assert(require("snowmoon.core.checkpoint_file").with_file(gz, "rb",
        function(file) return file:read("*a") end))
    write(truncated_gz, content_gz:sub(1, math.max(1, math.floor(#content_gz / 2))))
    check.fails("truncated WebDataset tar", function() sm.data.webdataset(truncated_gz) end)
    write(truncated_gz, content_gz:sub(1, -5))
    check.fails("truncated WebDataset tar", function() sm.data.webdataset(truncated_gz) end)
    os.remove(gz); os.remove(truncated_gz)

    local relocated = sm.data.webdataset({ relocated1, relocated2 })
    assert(relocated:fingerprint() == fingerprint)
    assert(relocated:read(2).txt == "third")
    relocated:close()

    local external = sm.data.webdataset(shard1, { fingerprint = "stable-shards" })
    assert(external:fingerprint() == "webdataset-v1:shards=1:external:stable-shards")
    external:close()

    check.fails("WebDataset source is closed", function() sm.data.stream(source, { batch_size = 2 }) end)
    local streaming = sm.data.webdataset({ shard1, shard2 })
    local loader = sm.data.stream(streaming, { batch_size = 2 })
    local batch = loader()
    assert(#batch == 2 and batch[1].__key__ == "000001" and batch[2].txt == "world")
    local saved = loader:state_dict()
    local resumed_source = sm.data.webdataset({ relocated1, relocated2 })
    local resumed = sm.data.stream(resumed_source, { batch_size = 2 })
    resumed:load_state_dict(saved)
    local tail = resumed()
    assert(#tail == 1 and tail[1].txt == "third" and resumed() == nil)
    streaming:close()
    resumed_source:close()

    local renamed = sm.data.webdataset({ shard1, shard2 }, { fingerprint = "other-source" })
    local mismatch = sm.data.stream(renamed, { batch_size = 2 })
    check.fails("fingerprint mismatch", function() mismatch:load_state_dict(saved) end)
    renamed:close()

    local projected = sm.data.webdataset({ shard1, shard2 }, { fields = { "txt" } })
    local projected_fingerprint = projected:fingerprint()
    assert(projected_fingerprint ~= fingerprint
        and projected_fingerprint:find(":fields=1:3:txt:", 1, true) ~= nil)
    local projected_sample = projected:read(0)
    assert(projected_sample.__key__ == "000001" and projected_sample.txt == "hello"
        and projected_sample.json == nil and projected_sample.data == nil)
    projected:close()
    local projected_pair = sm.data.webdataset(pair_shard, { fields = { "json", "txt" } })
    local pair_sample = projected_pair:read(0)
    assert(pair_sample.__key__ == "000001" and pair_sample.json == '{"a":1}' and pair_sample.txt == "hello")
    projected_pair:close()
    local projected_stream = sm.data.webdataset({ shard1, shard2 }, { fields = { "txt" } })
    local projected_loader = sm.data.stream(projected_stream, { batch_size = 2 })
    local projected_saved = projected_loader:state_dict()
    local projected_resumed_source = sm.data.webdataset({ shard1, shard2 }, { fields = { "txt" } })
    local projected_resumed = sm.data.stream(projected_resumed_source, { batch_size = 2 })
    projected_resumed:load_state_dict(projected_saved)
    assert(projected_loader() ~= nil and projected_resumed() ~= nil)
    projected_stream:close(); projected_resumed_source:close()
    local different_fields = sm.data.webdataset(pair_shard, { fields = { "json", "txt" } })
    local different_loader = sm.data.stream(different_fields, { batch_size = 2 })
    check.fails("fingerprint mismatch", function() different_loader:load_state_dict(projected_saved) end)
    different_fields:close()
    local differently_ordered = sm.data.webdataset({ shard1, shard2 }, { fields = { "txt" } })
    assert(differently_ordered:fingerprint() == projected_fingerprint)
    differently_ordered:close()
    check.fails("missing requested field: json", function()
        sm.data.webdataset({ shard1, shard2 }, { fields = { "txt", "json" } })
    end)
    check.fails("WebDataset fields must select at least one field", function()
        sm.data.webdataset(shard1, { fields = {} })
    end)
    check.fails("duplicate WebDataset field selection: txt", function()
        sm.data.webdataset(shard1, { fields = { "txt", "txt" } })
    end)
    check.fails("WebDataset fields entries must be nonempty strings", function()
        sm.data.webdataset(shard1, { fields = { "txt", "" } })
    end)
    check.fails("WebDataset fields entries must be nonempty strings", function()
        sm.data.webdataset(shard1, { fields = { "txt", 1 } })
    end)

    write_tar(extra, {
        { name = "dir/000010.bin", content = "abc" },
        { name = "nodot", content = "xyz" },
        { pax = "23 path=dir/000011.txt\n9 size=2\n", name = "PaxHeader" },
        { name = "ignored.txt", content = "pipe" },
    })
    local pax = sm.data.webdataset(extra)
    local sample = pax:read(0)
    assert(sample.__key__ == "000010" and sample.bin == "abc")
    local nodot = pax:read(1)
    assert(nodot.__key__ == "nodot" and nodot.data == "xyz")
    pax:close()

    check.fails("duplicate WebDataset field", function()
        local bad = os.tmpname()
        write_tar(bad, {
            { name = "000001.txt", content = "a" },
            { name = "000001.txt", content = "b" },
        })
        local ok_create = pcall(sm.data.webdataset, bad)
        os.remove(bad)
        assert(not ok_create)
        error("duplicate WebDataset field")
    end)
    local bad_checksum = os.tmpname()
    write_tar(bad_checksum, { { name = "000001.txt", content = "a" } })
    local content = assert(require("snowmoon.core.checkpoint_file").with_file(bad_checksum, "rb",
        function(file) return file:read("*a") end))
    local corrupted = content:sub(1, 100) .. "A" .. content:sub(102)
    write(bad_checksum, corrupted)
    check.fails("invalid WebDataset tar checksum", function() sm.data.webdataset(bad_checksum) end)
    os.remove(bad_checksum)

    local truncated = os.tmpname()
    write(truncated, tar_header("000001.txt", 5, "0")) -- missing data and end blocks
    check.fails("truncated WebDataset tar entry", function() sm.data.webdataset(truncated) end)
    os.remove(truncated)

    local unsupported = os.tmpname()
    write_tar(unsupported, {
        { name = "000001.txt", content = "x", raw_header = tar_header("000001.txt", 1, "7"), content = "x" },
    })
    check.fails("unsupported WebDataset tar entry type", function() sm.data.webdataset(unsupported) end)
    os.remove(unsupported)

    do
        local root = os.tmpname()
        os.remove(root)
        assert(os.execute("mkdir -p '" .. root .. "'"))
        local paths = {}
        for index = 0, 2 do
            paths[index + 1] = string.format("%s/part-%04d.tar", root, index)
            write_tar(paths[index + 1], {
                { name = string.format("%06d.txt", index + 1), content = "part" .. index },
            })
        end
        local braced = sm.data.webdataset(root .. "/part-{0000..0002}.tar")
        assert(braced:read(0).__key__ == "000001" and braced:read(2).txt == "part2")
        local explicit = sm.data.webdataset(paths)
        assert(braced:fingerprint() == explicit:fingerprint())
        braced:close(); explicit:close()
        local alternatives = sm.data.webdataset(root .. "/part-{0000,0002}.tar")
        assert(alternatives:read(0).__key__ == "000001" and alternatives:read(1).__key__ == "000003")
        assert(alternatives:read(2) == nil)
        alternatives:close()
        local reversed = sm.data.webdataset(root .. "/part-{0002..0000}.tar")
        assert(reversed:read(0).__key__ == "000003" and reversed:read(1).__key__ == "000002"
            and reversed:read(2).__key__ == "000001")
        reversed:close()
        check.fails("duplicate WebDataset shard", function()
            sm.data.webdataset({ paths[1], root .. "/part-{0000}.tar" })
        end)
        check.fails("invalid WebDataset brace pattern", function()
            sm.data.webdataset(root .. "/part-{0000..0002.tar")
        end)
        check.fails("invalid WebDataset brace pattern", function()
            sm.data.webdataset(root .. "/part-{0000,}.tar")
        end)
        assert(os.execute("rm -rf '" .. root .. "'"))
    end
    check.fails("WebDataset requires at least one shard", function() sm.data.webdataset({}) end)
    check.fails("WebDataset shards must be", function() sm.data.webdataset({ 1 }) end)
    check.fails("unknown WebDataset option", function() sm.data.webdataset(shard1, { bogus = true }) end)
    check.fails("WebDataset fingerprint must be", function() sm.data.webdataset(shard1, { fingerprint = "" }) end)
    check.fails("cannot open WebDataset shard", function() sm.data.webdataset("/nonexistent-webdataset.tar") end)
    source = nil
end)
os.remove(shard1); os.remove(shard2); os.remove(relocated1); os.remove(relocated2); os.remove(extra)
os.remove(pair_shard)
if not ok then error(failure, 0) end
print("PASS CPU WebDataset tar shards, grouping, PAX paths, fingerprints, and stream resume")
