-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local darwin = ffi.os == "OSX"

ffi.cdef[[
int socketpair(int domain, int type, int protocol, int sv[2]);
int setsockopt(int fd, int level, int option, const void *value, unsigned int length);
int fcntl(int fd, int command, ...);
long send(int fd, const void *buffer, size_t length, int flags);
long recv(int fd, void *buffer, size_t length, int flags);
struct sm_pollfd { int fd; short events, revents; };
int posix_spawnp(int *pid, const char *path, const void *actions, const void *attributes,
    char *const argv[], char *const envp[]);
int kill(int pid, int signal);
int waitpid(int pid, int *status, int options);
int close(int fd);
char *strerror(int error);
char ***_NSGetEnviron(void);
extern char **environ;
]]
ffi.cdef("int poll(struct sm_pollfd *fds, " .. (darwin and "unsigned int" or "unsigned long") .. " count, int timeout);")

local process = {}
local interrupted, again = 4, darwin and 35 or 11
local int_one = ffi.new("int[1]", 1)

local function failure(operation, errno)
    error(operation .. ": " .. ffi.string(ffi.C.strerror(errno)), 0)
end

local function configure(fd)
    if ffi.C.fcntl(fd, 2, ffi.cast("int", 1)) < 0 then failure("setting close-on-exec", ffi.errno()) end
    if darwin and ffi.C.setsockopt(fd, 0xffff, 0x1022, int_one, 4) < 0 then
        failure("setting SO_NOSIGPIPE", ffi.errno())
    end
end

local function cleanup(owner)
    local fd, pid = owner[0], owner[1]
    if fd >= 0 then ffi.C.close(fd) end
    owner[0], owner[1] = -1, 0
    if pid > 0 then
        local status
        repeat status = ffi.C.waitpid(pid, nil, 1) until status >= 0 or ffi.errno() ~= interrupted -- WNOHANG
        if status == 0 then
            ffi.C.kill(pid, 9)
            while ffi.C.waitpid(pid, nil, 0) < 0 and ffi.errno() == interrupted do end
        end
    end
end

function process.close(owner)
    ffi.gc(owner, nil)
    cleanup(owner)
end

function process.connect(fd)
    configure(fd)
end

local function spawn(executable, arguments, pid)
    local args = { executable }
    for _, value in ipairs(arguments) do args[#args + 1] = value end
    local argv = ffi.new("const char *[?]", #args + 1, args)
    argv[#args] = nil
    local environment = darwin and ffi.C._NSGetEnviron()[0] or ffi.C.environ
    return ffi.C.posix_spawnp(pid, executable, nil, nil, ffi.cast("char **", argv), environment)
end

function process.run(executable, arguments)
    assert(darwin or ffi.os == "Linux", "child processes require macOS or Linux")
    local pid = ffi.new("int[1]")
    local result = spawn(executable, arguments, pid)
    if result ~= 0 then failure("starting " .. executable, result) end
    local status = ffi.new("int[1]")
    repeat result = ffi.C.waitpid(pid[0], status, 0) until result >= 0 or ffi.errno() ~= interrupted
    if result < 0 then failure("waiting for " .. executable, ffi.errno()) end
    local signal = status[0] % 128
    if signal ~= 0 then return 128 + signal end
    return math.floor(status[0] / 256) % 256
end

function process.start(executable, arguments)
    assert(darwin or ffi.os == "Linux", "prefetch workers require macOS or Linux")
    local sockets = ffi.new("int[2]")
    if ffi.C.socketpair(1, 1, 0, sockets) < 0 then failure("opening worker socket", ffi.errno()) end
    local pid = ffi.new("int[1]")
    local ok, problem = pcall(function()
        configure(sockets[0])
        -- Only the child's endpoint remains open across exec.
        local args = {}
        for _, value in ipairs(arguments) do args[#args + 1] = value end
        args[#args + 1] = tostring(sockets[1])
        local status = spawn(executable, args, pid)
        if status ~= 0 then failure("starting prefetch worker", status) end
    end)
    ffi.C.close(sockets[1])
    if not ok then
        ffi.C.close(sockets[0])
        error(problem, 0)
    end
    return ffi.gc(ffi.new("int[2]", sockets[0], pid[0]), cleanup)
end

local function ready(fd, events, timeout)
    if timeout == nil then return end
    local request = ffi.new("struct sm_pollfd[1]", {{ fd = fd, events = events }})
    local result
    repeat result = ffi.C.poll(request, 1, timeout) until result >= 0 or ffi.errno() ~= interrupted
    if result < 0 then failure("polling prefetch worker", ffi.errno()) end
    assert(result > 0, "prefetch worker timed out")
end

function process.send(fd, value, timeout)
    local pointer = ffi.cast("const char *", value)
    local offset = 0
    local flags = darwin and 0 or 0x4000 -- Linux MSG_NOSIGNAL
    if timeout then flags = flags + (darwin and 0x80 or 0x40) end -- MSG_DONTWAIT
    while offset < #value do
        ready(fd, 4, timeout) -- POLLOUT
        local count = tonumber(ffi.C.send(fd, pointer + offset, math.min(#value - offset, 65536), flags))
        if count > 0 then
            offset = offset + count
        else
            local errno = ffi.errno()
            if count == 0 or (errno ~= interrupted and errno ~= again) then failure("sending to prefetch worker", errno) end
        end
    end
end

function process.receive(fd, size, timeout)
    local buffer = ffi.new("char[?]", math.min(size, 65536))
    local parts, offset = {}, 0
    while offset < size do
        ready(fd, 1, timeout) -- POLLIN
        local count = tonumber(ffi.C.recv(fd, buffer, math.min(size - offset, 65536), 0))
        if count == 0 then
            if offset == 0 then return nil end
            error("prefetch worker closed an incomplete message", 0)
        elseif count > 0 then
            parts[#parts + 1], offset = ffi.string(buffer, count), offset + count
        elseif ffi.errno() ~= interrupted then failure("receiving from prefetch worker", ffi.errno()) end
    end
    return table.concat(parts)
end

return process
