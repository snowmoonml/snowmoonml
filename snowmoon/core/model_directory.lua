-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local checkpoint_file = require("snowmoon.core.checkpoint_file")
local capture = require("snowmoon.core.capture")
local replay = require("snowmoon.core.replay")

ffi.cdef[[
int flock(int fd, int operation);
int renameat2(int oldfd, const char *oldpath, int newfd, const char *newpath, unsigned int flags);
int renamex_np(const char *oldpath, const char *newpath, unsigned int flags);
char *mkdtemp(char *template);
]]

local model_directory = {}
local shared_lock, exclusive_lock = 1, 2
local interrupted, already_exists = 4, 17

local function quote(path)
    return "'" .. path:gsub("'", "'\\''") .. "'"
end

local function remove_tree(path)
    local status = os.execute("rm -rf -- " .. quote(path))
    assert(status == 0, "cannot remove temporary model directory: " .. path)
end

local function copy_tree(source, destination)
    local status = os.execute("cp -pR " .. quote(source .. "/.") .. " " .. quote(destination .. "/"))
    assert(status == 0, "cannot stage existing model directory: " .. source)
end

local function temporary_directory(parent, prefix)
    local template = parent .. "/" .. prefix .. "XXXXXX"
    local name = ffi.new("char[?]", #template + 1, template)
    local created = ffi.C.mkdtemp(name)
    assert(created ~= nil, "cannot create temporary model directory in " .. parent .. ": "
        .. ffi.string(ffi.C.strerror(ffi.errno())))
    return ffi.string(created)
end

local function split_directory(directory)
    assert(type(directory) == "string" and directory ~= "" and not directory:find("\0", 1, true),
        "expected a model directory path")
    local normalized = directory:gsub("/+$", "")
    assert(normalized ~= "" and normalized ~= "/", "expected a model directory path")
    local parent, name = normalized:match("^(.*)/([^/]+)$")
    if parent == nil then parent, name = ".", normalized end
    if parent == "" then parent = "/" end
    assert(name ~= "" and name ~= "." and name ~= "..", "expected a model directory path")
    return parent, name
end

local function with_fd(path, operation)
    local fd = ffi.C.open(path, 0)
    assert(fd >= 0, "cannot open model path: " .. path)
    local ok, result = pcall(operation, fd)
    local closed = ffi.C.close(fd)
    if not ok then error(result, 0) end
    assert(closed == 0, "cannot close model path: " .. path)
    return result
end

local function system_error()
    return ffi.string(ffi.C.strerror(ffi.errno()))
end

local function sync(fd, path)
    if ffi.C.fsync(fd) ~= 0 then error("cannot sync " .. path .. ": " .. system_error(), 0) end
end

local function sync_tree(path)
    -- Flush copied files and each directory from the leaves to the root.
    local command = "find " .. quote(path) .. " -depth \\( -type f -o -type d \\) -print0 && printf '\\000'"
    local listing = assert(io.popen(command, "r"))
    local paths = listing:read("*a")
    assert(listing:close() and paths and paths:sub(-2) == "\0\0", "cannot enumerate staged model: " .. path)
    for entry in paths:gmatch("([^%z]+)%z") do
        with_fd(entry, function(fd) sync(fd, entry) end)
    end
end

local function lock(fd, mode)
    while ffi.C.flock(fd, mode) ~= 0 do
        if ffi.errno() ~= interrupted then error("cannot lock model directory: " .. system_error(), 0) end
    end
end

local function atomic_rename(parent_fd, stage, target, exists)
    local result
    if ffi.os == "Linux" then
        -- RENAME_EXCHANGE and RENAME_NOREPLACE.
        result = ffi.C.renameat2(parent_fd, stage, parent_fd, target, exists and 2 or 1)
    elseif ffi.os == "OSX" then
        -- RENAME_SWAP and RENAME_EXCL.
        result = ffi.C.renamex_np(stage, target, exists and 2 or 4)
    else
        error("atomic model-directory publication requires macOS or Linux", 0)
    end
    if result ~= 0 then
        if ffi.errno() == already_exists and not exists then
            error("model directory appeared during publication: " .. target, 0)
        end
        error("cannot publish model directory atomically: " .. target .. ": " .. system_error(), 0)
    end
end

function model_directory.output(staging, name)
    assert(type(name) == "string" and name:sub(1, 1) ~= "/", "expected a relative model output path")
    local output = checkpoint_file.destination(staging .. "/" .. name)
    assert(output:sub(1, #staging + 1) == staging .. "/", "model output must stay inside the staged directory")
    return output
end

function model_directory.read(directory, read, options)
    local target = checkpoint_file.absolute(directory)
    local parent = target:match("^(.*)/[^/]+$") or "/"
    if parent == "" then parent = "/" end
    return with_fd(parent, function(fd)
        lock(fd, shared_lock)
        return read(target, options)
    end)
end

function model_directory.publish(directory, overwrite, write)
    capture.require_eager("publishing a model directory")
    replay.reject("publishing a model directory")
    assert(type(overwrite) == "boolean", "model directory overwrite must be a boolean")
    assert(type(write) == "function", "model directory publish expects a writer function")
    local parent, name = split_directory(directory)
    local parent_path = checkpoint_file.absolute(parent)
    local target = parent_path:gsub("/$", "") .. "/" .. name
    with_fd(parent_path, function(parent_fd)
        lock(parent_fd, exclusive_lock)
        local exists = checkpoint_file.exists(target)
        if exists then
            assert(checkpoint_file.is_directory(target), target .. " is not a directory")
            assert(ffi.C.readlink(target, ffi.new("char[1]"), 1) < 0,
                "model publication requires a real directory: " .. target)
        end
        local stage = temporary_directory(parent_path:gsub("/$", ""), ".snowmoon-model-")
        local published = false
        local ok, problem = pcall(function()
            if exists then copy_tree(target, stage) end
            write(stage)
            sync_tree(stage)
            atomic_rename(parent_fd, stage, target, exists)
            published = true
            sync(parent_fd, parent_path)
        end)
        if not ok then
            if not published then pcall(remove_tree, stage) end
            error(problem, 0)
        end
        -- After a durable swap the stage contains the retired directory.
        if exists then pcall(remove_tree, stage) end
    end)
    return directory
end

return model_directory
