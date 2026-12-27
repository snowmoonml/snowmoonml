-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local bit = require("bit")
local files = require("snowmoon.core.checkpoint_file")
local json = require("snowmoon.core.json")

ffi.cdef[[
struct archive;
struct archive_entry;
struct archive *archive_read_disk_new(void);
int archive_read_disk_set_symlink_physical(struct archive *);
int archive_read_disk_entry_from_file(struct archive *, struct archive_entry *, int, const void *);
int archive_read_free(struct archive *);
struct archive *archive_write_new(void);
int archive_write_set_format_pax_restricted(struct archive *);
int archive_write_add_filter_gzip(struct archive *);
int archive_write_set_filter_option(struct archive *, const char *, const char *, const char *);
int archive_write_open_filename(struct archive *, const char *);
int archive_write_header(struct archive *, struct archive_entry *);
long archive_write_data(struct archive *, const void *, size_t);
int archive_write_close(struct archive *);
int archive_write_free(struct archive *);
const char *archive_error_string(struct archive *);
struct archive_entry *archive_entry_new(void);
struct archive_entry *archive_entry_clear(struct archive_entry *);
void archive_entry_free(struct archive_entry *);
void archive_entry_set_pathname(struct archive_entry *, const char *);
void archive_entry_set_filetype(struct archive_entry *, unsigned int);
void archive_entry_set_perm(struct archive_entry *, unsigned int);
void archive_entry_set_size(struct archive_entry *, int64_t);
void archive_entry_set_symlink(struct archive_entry *, const char *);
unsigned int archive_entry_filetype(struct archive_entry *);
unsigned int archive_entry_perm(struct archive_entry *);
int64_t archive_entry_size(struct archive_entry *);
int64_t archive_entry_ino64(struct archive_entry *);
long archive_entry_mtime(struct archive_entry *);
long archive_entry_mtime_nsec(struct archive_entry *);
const char *archive_entry_symlink(struct archive_entry *);
int rmdir(const char *);
]]

assert(#arg == 3, "usage: luajit scripts/freeze_candidate.lua ENGINE DOCS OUTPUT")
local archive
for _, name in ipairs({ "archive", "libarchive.so.13", "libarchive.so.20" }) do
    local ok, library = pcall(ffi.load, name)
    if ok then archive = library break end
end
assert(archive, "candidate freeze requires libarchive with gzip support")

local function quote(value)
    return "'" .. value:gsub("'", "'\\''") .. "'"
end

local function read_command(command)
    local pipe = assert(io.popen(command .. " && printf '\\001'", "r"))
    local response = files.with_open_file(pipe, function(file) return assert(file:read("*a")) end)
    assert(response:sub(-1) == "\1", "command failed: " .. command)
    return response:sub(1, -2)
end

local function check(handle, status)
    if status ~= 0 then
        local detail = archive.archive_error_string(handle)
        error(detail ~= nil and ffi.string(detail) or ("libarchive status " .. status), 0)
    end
end

local function entry()
    local value = archive.archive_entry_new()
    assert(value ~= nil, "cannot allocate an archive entry")
    return ffi.gc(value, archive.archive_entry_free)
end

local regular, symlink = tonumber("100000", 8), tonumber("120000", 8)

local function add_file(reader, writer, source_entry, output_entry, root, name)
    local source = root .. "/" .. name
    local parent = assert(source:match("^(.*)/[^/]+$"))
    assert(files.absolute(parent) == parent, "source path traverses a symlink: " .. name)
    local function inspect()
        archive.archive_entry_clear(source_entry)
        archive.archive_entry_set_pathname(source_entry, source)
        check(reader, archive.archive_read_disk_entry_from_file(reader, source_entry, -1, nil))
    end

    inspect()
    local kind = archive.archive_entry_filetype(source_entry)
    archive.archive_entry_clear(output_entry)
    archive.archive_entry_set_pathname(output_entry, name)
    archive.archive_entry_set_filetype(output_entry, kind)
    if kind == symlink then
        archive.archive_entry_set_perm(output_entry, tonumber("777", 8))
        archive.archive_entry_set_size(output_entry, 0)
        archive.archive_entry_set_symlink(output_entry, archive.archive_entry_symlink(source_entry))
        check(writer, archive.archive_write_header(writer, output_entry))
    else
        assert(kind == regular, "unsupported candidate entry: " .. name)
        local mode = archive.archive_entry_perm(source_entry)
        local size, inode = archive.archive_entry_size(source_entry), archive.archive_entry_ino64(source_entry)
        local mtime, nsec = archive.archive_entry_mtime(source_entry), archive.archive_entry_mtime_nsec(source_entry)
        local executable = bit.band(mode, tonumber("100", 8)) ~= 0
        archive.archive_entry_set_perm(output_entry, tonumber(executable and "755" or "644", 8))
        archive.archive_entry_set_size(output_entry, size)
        check(writer, archive.archive_write_header(writer, output_entry))
        local written = 0
        files.with_file(source, "rb", function(file)
            while true do
                local bytes, problem = file:read(65536)
                assert(problem == nil, problem)
                if bytes == nil then break end
                assert(archive.archive_write_data(writer, bytes, #bytes) == #bytes,
                    "cannot write candidate entry: " .. name)
                written = written + #bytes
            end
        end)
        inspect()
        assert(written == size and size == archive.archive_entry_size(source_entry)
            and inode == archive.archive_entry_ino64(source_entry) and mode == archive.archive_entry_perm(source_entry)
            and mtime == archive.archive_entry_mtime(source_entry) and nsec == archive.archive_entry_mtime_nsec(source_entry),
            "file changed during candidate freeze: " .. name)
    end
end

local checksum = os.execute("command -v sha256sum >/dev/null 2>&1") == 0 and "sha256sum" or "shasum -a 256"
local function freeze(root, output, name)
    local git = "git -C " .. quote(root) .. " "
    local revision = assert(read_command(git .. "rev-parse HEAD"):match("^(%x+)\n$"))
    local status_command = git .. "status --porcelain=v1 -z"
    local status = read_command(status_command)
    local paths, seen = {}, {}
    for path in read_command(git .. "ls-files --cached --others --exclude-standard -z"):gmatch("([^%z]+)%z") do
        if not seen[path] then
            paths[#paths + 1], seen[path] = path, true
        end
    end
    table.sort(paths)
    local writer, reader = archive.archive_write_new(), archive.archive_read_disk_new()
    assert(writer ~= nil and reader ~= nil, "cannot allocate archive handles")
    ffi.gc(writer, archive.archive_write_free)
    ffi.gc(reader, archive.archive_read_free)
    check(reader, archive.archive_read_disk_set_symlink_physical(reader))
    check(writer, archive.archive_write_set_format_pax_restricted(writer))
    check(writer, archive.archive_write_add_filter_gzip(writer))
    check(writer, archive.archive_write_set_filter_option(writer, "gzip", "timestamp", nil))
    local destination = output .. "/" .. name
    check(writer, archive.archive_write_open_filename(writer, destination))
    local source_entry, output_entry, count = entry(), entry(), 0
    for _, path in ipairs(paths) do
        if files.exists(root .. "/" .. path) then
            add_file(reader, writer, source_entry, output_entry, root, path)
            count = count + 1
        end
    end
    check(writer, archive.archive_write_close(writer))
    archive.archive_write_free(ffi.gc(writer, nil))
    archive.archive_read_free(ffi.gc(reader, nil))
    assert(read_command(status_command) == status, "working tree status changed during candidate freeze: " .. root)
    assert(read_command(git .. "rev-parse HEAD") == revision .. "\n", "revision changed during candidate freeze")
    local digest = assert(read_command(checksum .. " < " .. quote(destination)):match("^(%x+)"))
    assert(#digest == 64, "invalid SHA-256 digest")
    return { revision = revision, dirty = status ~= "", files = count, archive = name, sha256 = digest }
end

local engine, docs = files.absolute(arg[1]), files.absolute(arg[2])
local directory = arg[3]:gsub("/+$", "")
local parent = directory:match("^(.*)/[^/]+$") or "."
if parent == "" then parent = "/" end
assert(os.execute("mkdir -p -- " .. quote(parent)) == 0, "cannot create candidate parent directory")
local output = files.destination(directory)
assert(os.execute("mkdir -- " .. quote(output)) == 0, "cannot create new candidate directory")
local ok, problem = pcall(function()
    local engine_record = freeze(engine, output, "engine.tar.gz")
    local docs_record = freeze(docs, output, "docs.tar.gz")
    files.atomic_write(output .. "/candidate.json", function(file)
        assert(file:write(json.encode({ format = 1, engine = engine_record, docs = docs_record }), "\n"))
    end, false)
    print(engine_record.sha256, engine_record.archive)
    print(docs_record.sha256, docs_record.archive)
end)
if not ok then
    os.remove(output .. "/engine.tar.gz")
    os.remove(output .. "/docs.tar.gz")
    ffi.C.rmdir(output)
    error(problem, 0)
end
