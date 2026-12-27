-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")

ffi.cdef[[
int mkstemp(char *path);
int open(const char *path, int flags, ...);
int close(int fd);
long read(int fd, void *buffer, size_t count);
int fsync(int fd);
int link(const char *from, const char *to);
int access(const char *path, int mode);
long readlink(const char *path, char *buffer, size_t size);
char *realpath(const char *path, char *resolved);
void free(void *pointer);
char *strerror(int error);
]]

local file_missing, file_exists = 2, 17 -- POSIX errno values on Linux and macOS.
local checkpoint_file = {}

function checkpoint_file.with_open_file(file, operation)
    local ok, result = pcall(operation, file)
    local closed, problem = file:close()
    if not ok then error(result, 0) end
    assert(closed, problem)
    return result
end

function checkpoint_file.with_file(path, mode, operation)
    return checkpoint_file.with_open_file(assert(io.open(path, mode)), operation)
end

function checkpoint_file.absolute(path)
    assert(type(path) == "string" and not path:find("\0", 1, true), "invalid path")
    local resolved = ffi.C.realpath(path, nil)
    assert(resolved ~= nil, "cannot resolve path: " .. path)
    local full = ffi.string(resolved)
    ffi.C.free(resolved)
    return full
end

function checkpoint_file.destination(path)
    local parent, name = path:match("^(.*)/([^/]+)$")
    name = name or path
    assert(name ~= "" and name ~= "." and name ~= ".." and not name:find("/", 1, true)
        and not name:find("\0", 1, true), "expected a checkpoint file path")
    local directory = checkpoint_file.absolute(parent == "" and "/" or parent or ".")
    return directory:gsub("/$", "") .. "/" .. name
end

function checkpoint_file.exists(path)
    local byte = ffi.new("char[1]")
    if ffi.C.readlink(path, byte, 1) >= 0 or ffi.C.access(path, 0) == 0 then return true end
    local reason = ffi.errno()
    assert(reason == file_missing, path .. ": " .. ffi.string(ffi.C.strerror(reason)))
    return false
end

function checkpoint_file.is_directory(path)
    if not checkpoint_file.exists(path) then return false end
    local fd = ffi.C.open(path, 0)
    if fd < 0 then return false end
    local byte = ffi.new("char[1]")
    local result = ffi.C.read(fd, byte, 1)
    local reason = ffi.errno()
    ffi.C.close(fd)
    return result < 0 and reason == 21
end

function checkpoint_file.require_new(path)
    if checkpoint_file.exists(path) then
        error(path .. " already exists; pass --overwrite to replace it", 0)
    end
end

local function sync(fd, path)
    if ffi.C.fsync(fd) ~= 0 then error("cannot sync " .. path .. ": " .. ffi.string(ffi.C.strerror(ffi.errno())), 0) end
end

function checkpoint_file.sync_parent(path)
    local parent = path:match("^(.*)/[^/]+$") or "."
    if parent == "" then parent = "/" end
    local fd = ffi.C.open(parent, 0)
    assert(fd >= 0, "cannot open checkpoint directory " .. parent)
    local ok, problem = pcall(sync, fd, parent)
    local closed = ffi.C.close(fd)
    if not ok then error(problem, 0) end
    assert(closed == 0, "cannot close checkpoint directory " .. parent)
end

function checkpoint_file.link_new(source, path)
    if ffi.C.link(source, path) ~= 0 then
        local reason = ffi.errno()
        if reason == file_exists then error(path .. " already exists; pass --overwrite to replace it", 0) end
        error(path .. ": " .. ffi.string(ffi.C.strerror(reason)), 0)
    end
end

function checkpoint_file.atomic_write_with_path(path, write, replace, durable, on_publish, staging)
    local temporary_base = path
    if staging then temporary_base = staging.directory .. "/" .. path:match("([^/]+)$") end
    local template = temporary_base .. ".partial.XXXXXX"
    local name = ffi.new("char[?]", #template + 1, template)
    local fd = ffi.C.mkstemp(name)
    assert(fd >= 0, "cannot create temporary file for " .. path .. ": " .. ffi.string(ffi.C.strerror(ffi.errno())))
    local temporary = ffi.string(name)
    local ok, problem = pcall(function()
        checkpoint_file.with_file(temporary, "wb", function(file) return write(file, temporary) end)
        if durable then sync(fd, temporary) end
        local closed = ffi.C.close(fd)
        fd = -1
        assert(closed == 0, "cannot close temporary file " .. temporary)
        if staging and staging.before_publish then staging.before_publish(temporary) end
        if replace == false then
            -- Publishing with a link fails atomically if another process got here first.
            checkpoint_file.link_new(temporary, path)
        else
            assert(os.rename(temporary, path))
        end
        -- The destination is visible even if temporary cleanup or fsync fails.
        if on_publish then on_publish(path) end
        if replace == false then assert(os.remove(temporary)) end
        if durable then checkpoint_file.sync_parent(path) end
    end)
    if not ok then
        if fd >= 0 then ffi.C.close(fd) end
        os.remove(temporary)
        error(problem, 0)
    end
end

function checkpoint_file.atomic_write(path, write, replace, durable, on_publish, staging)
    return checkpoint_file.atomic_write_with_path(path, function(file) return write(file) end,
        replace, durable, on_publish, staging)
end

return checkpoint_file
