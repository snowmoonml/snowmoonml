-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local files = require("snowmoon.core.checkpoint_file")

ffi.cdef[[
struct archive;
struct archive_entry;
struct archive *archive_read_new(void);
int archive_read_support_filter_gzip(struct archive *);
int archive_read_support_format_tar(struct archive *);
int archive_read_support_format_zip(struct archive *);
int archive_read_open_filename(struct archive *, const char *, size_t);
int archive_read_next_header(struct archive *, struct archive_entry **);
long archive_read_data(struct archive *, void *, size_t);
int archive_read_free(struct archive *);
const char *archive_error_string(struct archive *);
const char *archive_entry_pathname(struct archive_entry *);
const char *archive_entry_hardlink(struct archive_entry *);
unsigned int archive_entry_filetype(struct archive_entry *);
unsigned int archive_entry_perm(struct archive_entry *);
]]

local package_evidence = {}
local package_version = "0.1.0-1"
local rockspec = "snowmoon-" .. package_version .. ".rockspec"
local identity_path = "lua/snowmoon/build_identity.lua"
local regular_file, directory = tonumber("100000", 8), tonumber("40000", 8)
local archive

local function quote(value)
    return "'" .. value:gsub("'", "'\\''") .. "'"
end

local function read_command(command)
    local pipe = assert(io.popen(command .. " && printf '\\001'", "r"))
    local output = files.with_open_file(pipe, function(file) return assert(file:read("*a")) end)
    assert(output:sub(-1) == "\1", "package evidence command failed: " .. command)
    return output:sub(1, -2)
end

local function is_digest(value)
    return type(value) == "string" and #value == 64 and value:match("^[0-9a-f]+$")
end

local function with_scratch(operation)
    local scratch = assert(read_command("mktemp -d"):match("^(.-)\n$"))
    local ok, result = pcall(operation, scratch)
    local removed = os.execute("rm -rf -- " .. quote(scratch))
    if not ok then error(result, 0) end
    assert(removed == 0, "cannot remove package evidence scratch directory")
    return result
end

local function write(path, data)
    files.with_file(path, "wb", function(file) assert(file:write(data)) end)
end

local checksum = os.execute("command -v sha256sum >/dev/null 2>&1") == 0 and "sha256sum" or "shasum -a 256"
local function digest(scratch, data)
    write(scratch .. "/input", data)
    local result = read_command(checksum .. " < " .. quote(scratch .. "/input")):match("^([0-9a-f]+) [ *]%-\n$")
    assert(is_digest(result), "cannot read package evidence digest")
    return result
end

local function check_zip_path(name, seen)
    local normalized = name:gsub("/$", "")
    assert(normalized ~= "" and not name:find("[%c\\]") and name:sub(1, 1) ~= "/"
        and not name:find("//", 1, true), "invalid package member path: " .. name)
    for segment in normalized:gmatch("[^/]+") do
        assert(segment ~= "." and segment ~= "..", "invalid package member path: " .. name)
    end
    assert(not seen[normalized], "repeated package member path: " .. name)
    seen[normalized] = true
end

local function read_members(path, zip, select_member)
    if not archive then
        for _, name in ipairs({ "archive", "libarchive.so.13", "libarchive.so.20" }) do
            local ok, library = pcall(ffi.load, name)
            if ok then archive = library break end
        end
        assert(archive, "package evidence requires libarchive")
    end
    local handle = archive.archive_read_new()
    assert(handle ~= nil, "cannot allocate package archive reader")
    ffi.gc(handle, archive.archive_read_free)
    local function check(status)
        if status == 0 then return end
        local problem = archive.archive_error_string(handle)
        error("cannot read package evidence archive " .. path .. ": " .. (problem ~= nil and ffi.string(problem) or status), 0)
    end
    local ok, result = pcall(function()
        if zip then
            check(archive.archive_read_support_format_zip(handle))
        else
            check(archive.archive_read_support_filter_gzip(handle))
            check(archive.archive_read_support_format_tar(handle))
        end
        check(archive.archive_read_open_filename(handle, path, 65536))
        local next_entry = ffi.new("struct archive_entry *[1]")
        local buffer = ffi.new("char[65536]")
        local members, seen = {}, {}
        while true do
            local status = archive.archive_read_next_header(handle, next_entry)
            if status == 1 then break end -- ARCHIVE_EOF
            check(status)
            local entry = next_entry[0]
            local name = ffi.string(archive.archive_entry_pathname(entry))
            local kind = archive.archive_entry_filetype(entry)
            if zip then check_zip_path(name, seen) end
            if kind ~= directory and (zip or select_member(name)) then
                assert(kind == regular_file and archive.archive_entry_hardlink(entry) == nil,
                    "package evidence member must be a regular file: " .. name)
                assert(not name:find("[%c\\]") and not members[name], "invalid or repeated package evidence member: " .. name)
                local chunks = {}
                while true do
                    local size = tonumber(archive.archive_read_data(handle, buffer, 65536))
                    if size == 0 then break end
                    if size < 0 then check(size) end
                    chunks[#chunks + 1] = ffi.string(buffer, size)
                end
                members[name] = { data = table.concat(chunks), permissions = archive.archive_entry_perm(entry) }
            end
        end
        return members
    end)
    local closed = archive.archive_read_free(ffi.gc(handle, nil))
    if not ok then error(result, 0) end
    assert(closed == 0, "cannot close package evidence archive: " .. path)
    return result
end

local source_files = {
    "snowmoon.lua", rockspec, "LICENSE", "LICENSE-BSD-3-Clause", "third-party/luajit.commit",
    "native/dlpack.c", "native/metal/bridge.m", "bin/snowmoon", "snowmoon/build_identity.lua",
}
local fixed = {}
for _, name in ipairs(source_files) do fixed[name] = true end

function package_evidence.read_source(engine_archive)
    local members = read_members(engine_archive, false, function(name)
        return fixed[name] or name:match("^snowmoon/") or name:match("^bin/") or name:match("^native/metal/")
    end)
    for _, name in ipairs(source_files) do
        assert(members[name], "missing archived package source member: " .. name)
    end
    local sorted = {}
    for name in pairs(members) do sorted[#sorted + 1] = name end
    table.sort(sorted)
    local source_checksum = with_scratch(function(scratch)
        for index, name in ipairs(sorted) do
            write(("%s/%08d"):format(scratch, index), members[name].data)
        end
        local listing = read_command("cd " .. quote(scratch) .. " && LC_ALL=C " .. checksum .. " [0-9]*")
        local hashes = {}
        for hash, ordinal in listing:gmatch("([0-9a-f]+) [ *](%d+)\n") do
            local index = tonumber(ordinal)
            assert(is_digest(hash) and sorted[index] and not hashes[index], "invalid package source checksum row")
            hashes[index] = hash .. "  " .. sorted[index] .. "\n"
        end
        for index, name in ipairs(sorted) do assert(hashes[index], "missing package source checksum: " .. name) end
        return digest(scratch, table.concat(hashes))
    end)
    return { members = members, source_checksum = source_checksum }
end

local function parse_identity(contents)
    local values = {}
    for _ = 1, 2 do contents = contents:gsub("^%-%-[^\n]*\n", "") end
    local body = assert(contents:match("^return {%s*\n(.-)}%s*$"), "invalid package build identity format")
    assert(body:sub(-1) == "\n", "invalid package build identity format")
    local format
    for line in body:gmatch("([^\n]+)\n") do
        if line == "    format = 1," then
            assert(not format, "repeated package build identity format")
            format = 1
        else
            local name, value = line:match('^    ([a-z_]+) = "([%w_.+%-]+)",$')
            assert(name and values[name] == nil, "invalid or repeated package build identity field")
            values[name] = value
        end
    end
    assert(format, "missing package build identity format")
    return values
end

local function require_log(log, build, hash)
    local identity = "PASS installed build identity " .. build.id .. " revision " .. build.source_revision
    local package = "PASS installed package archive SHA-256 " .. hash
    local seen_identity, seen_package = false, false
    files.with_file(log, "rb", function(file)
        for line in file:lines() do
            if line:find("PASS installed build identity ", 1, true) == 1 then
                assert(not seen_identity and line == identity, "installed build record differs from the retained rock: " .. log)
                seen_identity = true
            elseif line:find("PASS installed package archive SHA-256 ", 1, true) == 1 then
                assert(not seen_package and line == package, "installed package digest differs from the retained rock: " .. log)
                seen_package = true
            end
        end
    end)
    assert(seen_identity and seen_package, "missing installed package evidence in " .. log)
end

local function check_native(members, name, host)
    local entry = assert(members[name], "missing native package module: " .. name)
    local data = entry.data
    if host == "Darwin/arm64" then
        assert(data:sub(1, 8) == "\207\250\237\254\12\0\0\1" and data:sub(13, 16) == "\8\0\0\0",
            "wrong native package architecture: " .. name)
    else
        assert(data:sub(1, 7) == "\127ELF\2\1\1" and data:sub(17, 20) == "\3\0\62\0",
            "wrong native package architecture: " .. name)
    end
    members[name] = nil
end

function package_evidence.inspect(source, path, expected)
    local darwin = expected.host == "Darwin/arm64"
    assert(darwin or expected.host == "Linux/x86_64", "unsupported package evidence host: " .. expected.host)
    local platform = darwin and "darwin-arm64" or "linux-x86_64"
    local members = read_members(path, true)
    local build = parse_identity(assert(members[identity_path], "missing package build identity").data)
    local identity = {
        package_version = package_version, platform = platform, source_checksum = source.source_checksum,
        source_revision = expected.engine, docs_revision = expected.docs, luajit_revision = expected.luajit,
    }
    for key, value in pairs(identity) do
        assert(build[key] == value, "package build identity differs from the candidate: " .. key)
    end
    for key in pairs(build) do
        assert(identity[key] or key == "id", "unexpected package build identity field: " .. key)
    end
    local expected_id = with_scratch(function(scratch)
        return digest(scratch, table.concat({ package_version, expected.engine, source.source_checksum,
            expected.luajit, platform, expected.docs }, "|"))
    end)
    assert(build.id == expected_id, "package build ID differs from its identity fields")
    members[identity_path] = nil
    for name, entry in pairs(source.members) do
        local member_name
        if name == "snowmoon.lua" or (name:match("^snowmoon/") and name ~= "snowmoon/build_identity.lua") then
            member_name = "lua/" .. name
        elseif name == "LICENSE" or name == "LICENSE-BSD-3-Clause" then
            member_name = "doc/" .. name
        elseif name == rockspec or name:match("^bin/") then
            member_name = name
        end
        if member_name then
            local member = assert(members[member_name], "missing package source member: " .. member_name)
            assert(member.data == entry.data, "package source differs from the candidate: " .. member_name)
            if member_name == "bin/snowmoon" then
                assert(member.permissions % 128 >= 64, "package launcher is not executable")
            end
            members[member_name] = nil
        end
    end
    check_native(members, "lib/snowmoon/_dlpack.so", expected.host)
    if darwin then check_native(members, "lib/snowmoon/_metal.so", expected.host) end
    assert(members.rock_manifest, "missing package manifest")
    members.rock_manifest = nil
    local extra = next(members)
    assert(not extra, "unexpected package member: " .. tostring(extra))
    return build
end

function package_evidence.verify(source, checked, digests, expected)
    local arch = expected.host == "Darwin/arm64" and "macosx-aarch64" or "linux-x86_64"
    local rock_name = "package/snowmoon-" .. package_version .. "." .. arch .. ".rock"
    local path = assert(checked[rock_name], "missing checksummed package for " .. expected.host)
    for name in pairs(checked) do
        if name:match("^package/.*%.rock$") then assert(name == rock_name, "unexpected additional release rock: " .. name) end
    end
    local build = package_evidence.inspect(source, path, expected)
    local hash = digests[rock_name]
    require_log(checked["test-rock.log"], build, hash)
    require_log(checked["test-release.log"], build, hash)
    return { artifact = rock_name, sha256 = hash, build_id = build.id, source_checksum = source.source_checksum }
end

return package_evidence
