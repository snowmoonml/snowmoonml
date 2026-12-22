-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local make_allocator = require("snowmoon.backend.cuda.allocator")
local ffi = require("ffi")

local api = { cudart = {}, check = function(status) assert(status == 0) end }
local live = {}
function api.cudart.cudaMalloc(result, bytes)
    local owner = ffi.new("uint8_t[?]", bytes)
    result[0] = owner
    live[#live + 1] = owner
    return 0
end
local allocator = make_allocator(api)
local format = ffi.typeof("float *")
local kept, missing, label = sm.memory.scope(function(value)
    local temporary = allocator.allocate(64, format)
    local escaping = allocator.allocate(128, format)
    local tensor = sm.tensor({ value, 2, 3, 4 }, { 2, 2 }, { requires_grad = true })
    assert(allocator.stats().allocated_bytes == 512 and temporary ~= nil)
    return { pointer = escaping, result = tensor:transpose(1, 2):sum(), leaf = tensor }, nil, "kept"
end, 1)
assert(kept.pointer ~= nil and missing == nil and label == "kept")
assert(allocator.stats().allocated_bytes == 256 and allocator.stats().cached_bytes == 256)
kept.result:backward()
check.tensor(kept.leaf.grad, { 2, 2 }, { 1, 1, 1, 1 })
check.fails("scope error", function()
    sm.memory.scope(function()
        local temporary = allocator.allocate(64, format)
        assert(temporary ~= nil and allocator.stats().allocated_bytes == 512)
        error("scope error")
    end)
end)
assert(allocator.stats().allocated_bytes == 256)
