-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local codec = require("snowmoon.core.codec")
local process = require("snowmoon.core.process")

local worker = {}

function worker.pack(...)
    return { n = select("#", ...), ... }
end

local function encode(value, limit)
    local parts, length = {}, 0
    codec.write({ write = function(_, chunk)
        length = length + #chunk
        assert(length <= limit, "prefetch message exceeds max_batch_bytes")
        parts[#parts + 1] = chunk
        return true
    end }, value, true)
    return table.concat(parts)
end

local function decode(data)
    local position = 0
    return codec.read({
        seek = function(_, mode, offset)
            if mode == "end" then position = #data
            elseif mode == "set" then position = offset
            elseif mode == "cur" then position = position + offset end
            return position
        end,
        read = function(_, count)
            local part = data:sub(position + 1, position + count)
            position = position + count
            return part
        end,
    })
end

local function send(fd, data, timeout)
    process.send(fd, ffi.string(ffi.new("uint32_t[1]", #data), 4), timeout)
    process.send(fd, data, timeout)
end

local function receive(fd, limit, timeout)
    local head = process.receive(fd, 4, timeout)
    if head == nil then return nil end
    local size = ffi.new("uint32_t[1]")
    ffi.copy(size, head, 4)
    assert(size[0] > 0 and size[0] <= limit, "invalid prefetch message size")
    return assert(process.receive(fd, size[0], timeout), "prefetch worker closed without a message body")
end

function worker.submit(fd, input, limit, timeout)
    send(fd, encode(input, limit), timeout)
end

function worker.collect(fd, limit, timeout)
    local response = decode(assert(receive(fd, limit, timeout), "prefetch worker exited before returning a batch"))
    if response.error then error(response.error, 0) end
    return response
end

function worker.run(module, limit, fd)
    process.connect(fd)
    local ready, mapper = pcall(require, module)
    while true do
        local data = receive(fd, limit)
        if data == nil then return end
        local ok, response = pcall(function()
            assert(ready, mapper)
            assert(type(mapper) == "function", "prefetch map module must return a function")
            local args = decode(data)
            local result = worker.pack(mapper(unpack(args, 1, args.n)))
            assert(result[1] ~= nil, "prefetch map must return a non-nil batch")
            return encode(result, limit)
        end)
        if not ok then response = encode({ error = tostring(response):sub(1, 768) }, limit) end
        send(fd, response)
    end
end

return worker
