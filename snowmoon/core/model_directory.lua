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
int unlink(const char *path);
int rmdir(const char *path);
]]

local model_directory = {}
local shared_lock, exclusive_lock = 1, 2
local interrupted, already_exists = 4, 17
local transaction_prefix = ".snowmoon-model-txn-"
local intent_version = "snowmoon-model-directory-v1\n"
local absent = "-"
local stat_command = ffi.os == "OSX" and "stat -f '%d:%i' " or "stat -c '%d:%i' "
local alternate_weights = {
    ["model.safetensors"] = "model.safetensors.index.json",
    ["model.safetensors.index.json"] = "model.safetensors",
}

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

local function list_paths(path, command)
    local listing = assert(io.popen(command .. " && printf '\\000'", "r"))
    local paths = listing:read("*a")
    assert(listing:close() and paths and (paths == "\0" or paths:sub(-2) == "\0\0"),
        "cannot enumerate model paths: " .. path)
    return paths:gmatch("([^%z]+)%z")
end

local function sync_tree(path)
    -- Flush copied files and each directory from the leaves to the root.
    local command = "find " .. quote(path) .. " -depth \\( -type f -o -type d \\) -print0"
    for entry in list_paths(path, command) do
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

local function directory_id(path)
    local listing = assert(io.popen(stat_command .. quote(path) .. " 2>/dev/null", "r"))
    local id = listing:read("*l")
    listing:close()
    if id and id:match("^%d+:%d+$") then return id end
end

local function intent_header(transaction)
    return intent_version .. transaction:match("([^/]+)$") .. "\n"
end

local function read_intent(transaction, name)
    local record = transaction .. "/intent"
    local quoted = quote(record)
    if os.execute("test -f " .. quoted .. " && test ! -L " .. quoted) ~= 0 then return end
    local file = io.open(record, "rb")
    if not file then return end
    local header = intent_header(transaction)
    -- Device and inode are unsigned integers bounded by the platform word size.
    local contents = file:read(#header + #name + 128)
    file:close()
    if not contents or contents:sub(1, #header) ~= header then return end
    local staged, previous, target_name = contents:sub(#header + 1):match("^(%d+:%d+)\n([%d:-]+)\n(.*)$")
    if target_name == name and (previous == absent or previous:match("^%d+:%d+$")) then
        return staged, previous
    end
end

local function remove_transaction(transaction, parent_fd, parent_path)
    local stage, record = transaction .. "/model", transaction .. "/intent"
    if checkpoint_file.exists(stage) then
        local path = quote(stage)
        assert(os.execute("test -d " .. path .. " && test ! -L " .. path) == 0,
            "invalid model transaction payload: " .. stage)
        remove_tree(stage)
        with_fd(transaction, function(fd) sync(fd, transaction) end)
    end
    -- Keep the record until the payload is gone so a failed removal is retryable.
    if checkpoint_file.exists(record) then
        assert(ffi.C.unlink(record) == 0, "cannot remove model transaction record: " .. record)
    end
    assert(ffi.C.rmdir(transaction) == 0, "cannot remove model transaction directory: " .. transaction)
    sync(parent_fd, parent_path)
end

local function recover_transactions(parent_fd, parent_path, target, name, current)
    -- Expand the reserved prefix without inspecting unrelated sibling entries.
    local prefix = quote(parent_path:gsub("/$", "") .. "/" .. transaction_prefix)
    local command = "for path in " .. prefix .. "??????; do "
        .. 'if test -d "$path" && test ! -L "$path"; then printf "%s\\000" "$path"; fi; done'
    for transaction in list_paths(parent_path, command) do
        if transaction ~= target then
            local staged, previous = read_intent(transaction, name)
            local stage = transaction .. "/model"
            if staged then
                local payload = absent
                if checkpoint_file.exists(stage) then payload = directory_id(stage) end
                local before_swap = current == previous and (payload == staged or payload == absent)
                local after_swap = current == staged and (payload == previous or payload == absent)
                if before_swap or after_swap then
                    -- Make a visible swap durable before removing either generation.
                    with_fd(transaction, function(fd) sync(fd, transaction) end)
                    sync(parent_fd, parent_path)
                    pcall(remove_transaction, transaction, parent_fd, parent_path)
                end
            end
        end
    end
end

function model_directory.output(staging, name)
    assert(type(name) == "string" and name:sub(1, 1) ~= "/", "expected a relative model output path")
    local output = checkpoint_file.destination(staging .. "/" .. name)
    assert(output:sub(1, #staging + 1) == staging .. "/", "model output must stay inside the staged directory")
    return output
end

function model_directory.weight_output(staging, name, overwrite)
    local output = model_directory.output(staging, name)
    local alternate_name = alternate_weights[output:sub(#staging + 2)]
    if alternate_name == nil then return output end

    -- Default loaders discover both canonical names. Retire the other entry
    -- in the private stage so the swap publishes one canonical layout.
    local alternate = staging .. "/" .. alternate_name
    if overwrite then
        if checkpoint_file.exists(alternate) and ffi.C.unlink(alternate) ~= 0 then
            error("cannot retire previous model weights " .. alternate .. ": " .. system_error(), 0)
        end
    else
        checkpoint_file.require_new(alternate)
    end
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
        local previous = absent
        if exists then
            assert(checkpoint_file.is_directory(target), target .. " is not a directory")
            assert(ffi.C.readlink(target, ffi.new("char[1]"), 1) < 0,
                "model publication requires a real directory: " .. target)
            previous = assert(directory_id(target), "cannot identify model directory: " .. target)
        end
        recover_transactions(parent_fd, parent_path, target, name, previous)
        local transaction = temporary_directory(parent_path:gsub("/$", ""), transaction_prefix)
        local stage = transaction .. "/model"
        local staged
        local published = false
        local ok, problem = pcall(function()
            assert(os.execute("mkdir -m 700 " .. quote(stage)) == 0, "cannot create model stage: " .. stage)
            staged = assert(directory_id(stage), "cannot identify model stage: " .. stage)
            checkpoint_file.atomic_write(transaction .. "/intent", function(file)
                assert(file:write(intent_header(transaction) .. staged .. "\n" .. previous .. "\n" .. name))
            end, false, true)
            sync(parent_fd, parent_path)
            if exists then copy_tree(target, stage) end
            write(stage)
            assert(directory_id(stage) == staged, "model stage changed during publication: " .. stage)
            sync_tree(stage)
            with_fd(transaction, function(fd)
                sync(fd, transaction)
                if exists then
                    assert(directory_id(target) == previous, "model directory changed during publication: " .. target)
                end
                atomic_rename(parent_fd, stage, target, exists)
                published = true
                sync(fd, transaction)
                sync(parent_fd, parent_path)
            end)
        end)
        if not ok then
            if not published and directory_id(stage) == staged then
                pcall(remove_transaction, transaction, parent_fd, parent_path)
            end
            error(problem, 0)
        end
        if (exists and directory_id(stage) == previous) or (not exists and not checkpoint_file.exists(stage)) then
            pcall(remove_transaction, transaction, parent_fd, parent_path)
        end
    end)
    return directory
end

return model_directory
