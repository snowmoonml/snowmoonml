-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local files = require("snowmoon.core.checkpoint_file")

ffi.cdef[[
int flock(int fd, int operation);
char *mkdtemp(char *template);
int unlink(const char *path);
int rmdir(const char *path);
]]

local transactions = {}
local methods = {}
local transaction_prefix = ".snowmoon-shards-"
local intent_version = "snowmoon-shards-v1\n"
local lock_exclusive_nonblocking = 6
local interrupted = 4
local would_block = ffi.os == "OSX" and 35 or 11

local function quote(path)
    return "'" .. path:gsub("'", "'\\''") .. "'"
end

local function entries(pattern)
    local listing = assert(io.popen("for path in " .. pattern
        .. '; do printf "%s\\000" "$path"; done', "r"))
    local contents = assert(listing:read("*a"))
    assert(listing:close() and contents:sub(-1) == "\0", "cannot enumerate shard transactions")
    return contents:gmatch("([^%z]+)%z")
end

local function with_lock(path, operation)
    local fd = ffi.C.open(path, 0)
    if fd < 0 then return end
    while ffi.C.flock(fd, lock_exclusive_nonblocking) ~= 0 do
        local reason = ffi.errno()
        if reason ~= interrupted then
            ffi.C.close(fd)
            if reason == would_block then return end
            error("cannot lock shard transaction: " .. path, 0)
        end
    end
    local ok, problem = pcall(operation)
    local closed = ffi.C.close(fd)
    if not ok then error(problem, 0) end
    assert(closed == 0, "cannot close shard transaction: " .. path)
    return true
end

local function transaction(path, destination, stem, count, overwrite)
    local nonce = assert(path:match("([%w]+)$"))
    return setmetatable({
        path = path, payload = path .. "/files", destination = destination,
        directory = destination:match("^(.*)/[^/]+$"),
        stem = overwrite and stem .. "-" .. nonce or stem,
        count = count,
    }, { __index = methods })
end

function methods:shard_name(number)
    return ("%s-%05d-of-%05d.safetensors"):format(self.stem, number, self.count)
end

function methods:link_owner(number, temporary)
    local owned = self.payload .. "/owner-" .. tostring(number)
    files.link_new(temporary, owned)
    files.sync_parent(owned)
end

function methods:seal()
    files.atomic_write(self.path .. "/sealed", function() end, false, true)
end

local function is_real_directory(path)
    local quoted = quote(path)
    return os.execute("test -d " .. quoted .. " && test ! -L " .. quoted) == 0
end

local function rollback(tx)
    if not files.exists(tx.payload) then return end
    assert(is_real_directory(tx.payload), "invalid shard transaction directory: " .. tx.payload)
    local has_owners = false
    for owned in entries(quote(tx.payload .. "/owner-") .. "*") do
        local number = tonumber(owned:match("/owner%-(%d+)$"))
        if number and number >= 1 and number <= tx.count then
            has_owners = true
            local public = tx.directory .. "/" .. tx:shard_name(number)
            local left, right = quote(owned), quote(public)
            local same_link = os.execute("test ! -L " .. left .. " && test ! -L " .. right
                .. " && test -f " .. left .. " && test " .. left .. " -ef " .. right) == 0
            if same_link then
                assert(ffi.C.unlink(public) == 0, "cannot remove unpublished shard: " .. public)
            end
        end
    end
    if has_owners then files.sync_parent(tx.destination) end
end

local function finish(path)
    local payload = path .. "/files"
    -- Keep the intent and seal until the private ownership links are gone.
    assert(os.execute("rm -rf -- " .. quote(payload)) == 0, "cannot remove shard staging files: " .. payload)
    files.sync_parent(payload)
    for _, name in ipairs({ "/intent", "/sealed" }) do
        local entry = path .. name
        if files.exists(entry) then assert(ffi.C.unlink(entry) == 0, "cannot remove shard record: " .. entry) end
    end
    assert(ffi.C.rmdir(path) == 0, "cannot remove shard transaction: " .. path)
    files.sync_parent(path)
end

local function intent_header(path, filename)
    return intent_version .. path:match("([^/]+)$") .. "\n" .. filename .. "\n"
end

local function recover(directory, destination, filename, stem)
    for path in entries(quote(directory .. "/" .. transaction_prefix) .. "??????") do
        if path:match("/%.snowmoon%-shards%-%w%w%w%w%w%w$") and is_real_directory(path) then
            with_lock(path, function()
                local record = quote(path .. "/intent")
                if os.execute("test -f " .. record .. " && test ! -L " .. record) ~= 0 then return end
                local header = intent_header(path, filename)
                local file = io.open(path .. "/intent", "rb")
                if not file then return end
                local contents = file:read(#header + 32)
                file:close()
                if not contents or contents:sub(1, #header) ~= header then return end
                local mode, count = contents:sub(#header + 1):match("^([01])\n(%d+)\n$")
                count = tonumber(count)
                if not count or count < 1 or count >= 2^53 then return end
                local tx = transaction(path, destination, stem, count, mode == "1")
                -- A sealed attempt may have published an index consumed by another reader.
                if not files.exists(path .. "/sealed") then rollback(tx) end
                finish(path)
            end)
        end
    end
end

function transactions.write(destination, stem, count, overwrite, write)
    local directory, filename = destination:match("^(.*)/([^/]+)$")
    recover(directory, destination, filename, stem)
    local template = directory .. "/" .. transaction_prefix .. "XXXXXX"
    local buffer = ffi.new("char[?]", #template + 1, template)
    assert(ffi.C.mkdtemp(buffer) ~= nil, "cannot create shard transaction: " .. destination)
    local path = ffi.string(buffer)
    local tx = transaction(path, destination, stem, count, overwrite)
    assert(with_lock(path, function()
        local ok, problem = pcall(function()
            assert(os.execute("mkdir -m 700 " .. quote(tx.payload)) == 0, "cannot create shard staging files")
            files.atomic_write(path .. "/intent", function(file)
                assert(file:write(intent_header(path, filename), overwrite and "1" or "0", "\n", count, "\n"))
            end, false, true)
            files.sync_parent(path)
            write(tx)
        end)
        local can_finish = ok or tx.published or pcall(rollback, tx)
        if can_finish then pcall(finish, path) end
        if not ok then error(problem, 0) end
    end), "cannot open new shard transaction: " .. path)
end

return transactions
