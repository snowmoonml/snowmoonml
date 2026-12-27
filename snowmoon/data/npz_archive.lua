-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local bit = require("bit")
local archive = {}
local zip32_limit = 4294967295

local function u16(data, position)
    local a, b = data:byte(position, position + 1)
    return a + b * 256
end

local function u32(data, position)
    local a, b, c, d = data:byte(position, position + 3)
    return a + b * 256 + c * 65536 + d * 16777216
end

local function read_at(file, offset, count, limit, message)
    assert(offset >= 0 and count <= limit - offset, message)
    assert(file:seek("set", offset))
    local data = count == 0 and "" or file:read(count)
    assert(data and #data == count, message)
    return data
end

local function footer(tail, position, start)
    if tail:sub(position, position + 3) ~= "PK\5\6" or position + 21 + u16(tail, position + 20) ~= #tail then return end
    local count = u16(tail, position + 10)
    local bytes, offset = u32(tail, position + 12), u32(tail, position + 16)
    if count == 65535 or bytes == zip32_limit or offset == zip32_limit then
        return nil, "ZIP64 NPZ central directories are not supported"
    end
    if u16(tail, position + 4) ~= 0 or u16(tail, position + 6) ~= 0 or u16(tail, position + 8) ~= count then
        return nil, "multi-disk NPZ archives are not supported"
    end
    if offset + bytes ~= start + position - 1 then return nil, "invalid NPZ central directory bounds" end
    return count, offset, offset + bytes, tail:sub(position + 22)
end

local function directory(file)
    local size = assert(file:seek("end"))
    assert(size >= 22 and size < 2^53, "invalid NPZ archive size")
    local start = size - 22
    local tail = read_at(file, start, 22, size, "truncated NPZ archive footer")
    local count, offset, limit, comment = footer(tail, 1, start)
    if count then return count, offset, limit, comment end
    local diagnostic = offset
    start = math.max(0, size - 65557)
    tail = read_at(file, start, size - start, size, "truncated NPZ archive footer")
    -- A ZIP comment can contain a byte sequence that resembles another footer.
    for position = #tail - 22, 1, -1 do
        count, offset, limit, comment = footer(tail, position, start)
        if count then return count, offset, limit, comment end
        diagnostic = diagnostic or offset
    end
    error(diagnostic or "invalid NPZ archive: missing end of central directory or trailing data", 0)
end

-- NumPy uses a ZIP64 extra field in local headers even for small ZIP32 entries.
local function local_sizes(header, extra)
    local stored, decoded = u32(header, 19), u32(header, 23)
    local zip64 = stored == zip32_limit or decoded == zip32_limit
    if not zip64 then return stored, decoded, false end
    local cursor = 1
    while cursor + 3 <= #extra do
        local kind, length = u16(extra, cursor), u16(extra, cursor + 2)
        local first, last = cursor + 4, cursor + 3 + length
        assert(last <= #extra, "invalid NPZ local extra field")
        if kind == 1 then
            local function size64()
                assert(first + 7 <= last and u32(extra, first + 4) == 0, "unsupported NPZ local ZIP64 size")
                local value = u32(extra, first)
                first = first + 8
                return value
            end
            if decoded == zip32_limit then decoded = size64() end
            if stored == zip32_limit then stored = size64() end
            return stored, decoded, true
        end
        cursor = last + 1
    end
    error("missing NPZ local ZIP64 size field", 0)
end

local function descriptor_end(file, offset, limit, entry, zip64)
    local size = zip64 and 20 or 12
    local function matches(start)
        if start + size > limit then return false end
        local data = read_at(file, start, size, limit, "truncated NPZ data descriptor")
        if u32(data, 1) ~= entry.checksum or u32(data, 5) ~= entry.stored then return false end
        if zip64 then return u32(data, 9) == 0 and u32(data, 13) == entry.decoded and u32(data, 17) == 0 end
        return u32(data, 9) == entry.decoded
    end
    local signature = read_at(file, offset, 4, limit, "truncated NPZ data descriptor")
    if signature == "PK\7\8" and matches(offset + 4) then return offset + 4 + size end
    assert(matches(offset), "invalid NPZ data descriptor")
    return offset + size
end

local function locate(file, limit, entry, name, flags)
    local local_header = read_at(file, entry.offset, 30, limit, "truncated NPZ local header")
    assert(local_header:sub(1, 4) == "PK\3\4", "invalid NPZ archive: missing local header")
    assert(u16(local_header, 7) == flags and u16(local_header, 9) == entry.method,
        "NPZ local method or flags differ from the central directory")
    local name_length, extra_length = u16(local_header, 27), u16(local_header, 29)
    local name_offset = entry.offset + 30
    assert(read_at(file, name_offset, name_length, limit, "truncated NPZ local name") == name,
        "NPZ local name differs from the central directory")
    local extra = read_at(file, name_offset + name_length, extra_length, limit, "truncated NPZ local extra field")
    local stored, decoded, zip64 = local_sizes(local_header, extra)
    local crc, descriptor = u32(local_header, 15), bit.band(flags, 8) ~= 0
    if descriptor then
        assert((crc == 0 or crc == entry.checksum) and (stored == 0 or stored == entry.stored)
            and (decoded == 0 or decoded == entry.decoded), "NPZ local descriptor placeholders disagree with the central directory")
    else
        assert(crc == entry.checksum and stored == entry.stored and decoded == entry.decoded,
            "NPZ local sizes or CRC differ from the central directory")
    end
    local start = name_offset + name_length + extra_length
    local finish = start + entry.stored
    assert(finish <= limit, "truncated NPZ entry: " .. name)
    entry.start = start
    entry.finish = descriptor and descriptor_end(file, finish, limit, entry, zip64) or finish
end

function archive.entries(file)
    local count, offset, limit, comment = directory(file)
    local records, seen, ranges = {}, {}, {}
    local cursor = offset
    for index = 1, count do
        local header = read_at(file, cursor, 46, limit, "truncated NPZ central directory header")
        assert(header:sub(1, 4) == "PK\1\2", "invalid NPZ archive: missing central directory entry")
        local flags = u16(header, 9)
        if bit.band(flags, 1) ~= 0 then error("encrypted NPZ entries are not supported", 0) end
        assert(bit.band(flags, bit.bnot(0x080e)) == 0, "unsupported NPZ entry flags")
        assert(u16(header, 35) == 0, "multi-disk NPZ archives are not supported")
        local name_length, extra_length, comment_length = u16(header, 29), u16(header, 31), u16(header, 33)
        local name = read_at(file, cursor + 46, name_length, limit, "truncated NPZ central name")
        cursor = cursor + 46 + name_length + extra_length + comment_length
        assert(cursor <= limit, "truncated NPZ central directory entry")
        local key = name:match("^(.*)%.npy$") or name
        assert(key ~= "" and not name:find("\0", 1, true), "invalid NPZ entry name")
        assert(not seen[key], "NPZ archive contains duplicate entry: " .. key)
        local entry = { key = key, method = u16(header, 11), checksum = u32(header, 17),
            stored = u32(header, 21), decoded = u32(header, 25), offset = u32(header, 43) }
        assert(entry.stored ~= zip32_limit and entry.decoded ~= zip32_limit and entry.offset ~= zip32_limit,
            "ZIP64 NPZ central directory sizes are not supported")
        assert(entry.method == 0 or entry.method == 8,
            "NPZ entry compression method is not supported: " .. entry.method)
        assert(entry.method ~= 0 or entry.stored == entry.decoded, "invalid NPZ entry size")
        locate(file, offset, entry, name, flags)
        seen[key], records[index], ranges[index] = true, entry, entry
    end
    assert(cursor == limit, "invalid NPZ archive: central directory size mismatch")
    table.sort(ranges, function(left, right) return left.offset < right.offset end)
    local previous = 0
    for _, entry in ipairs(ranges) do
        assert(entry.offset >= previous, "NPZ entry ranges overlap")
        previous = entry.finish
    end
    return records, seen, comment
end

function archive.read_entry(file, entry)
    return read_at(file, entry.start, entry.stored, entry.finish, "truncated NPZ entry: " .. entry.key)
end

return archive
