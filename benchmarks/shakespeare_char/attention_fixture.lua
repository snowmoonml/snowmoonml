-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local tensor = require("snowmoon.core.tensor")

local format = "snowmoon-attention-v1"
local fixture = {}

function fixture.inputs(packed)
    local inputs = {}
    for i = 1, 3 do inputs[i] = packed:select(3, i):permute({ 1, 3, 2, 4 }) end
    return inputs
end

local function write(file, value)
    local host = tensor.state(value:to("cpu"))
    assert(file:write(ffi.string(host.buffer.data, host.count * 4)))
end

function fixture.save(path, layer, arguments, gradient)
    assert(ffi.abi("le"), "attention fixture requires little-endian floats")
    local q, k, v = tensor.state(arguments[1]), tensor.state(arguments[2]), tensor.state(arguments[3])
    local batch, heads, time, depth = unpack(q.shape)
    local count = batch * time * 3 * heads * depth
    assert(q.buffer == k.buffer and q.buffer == v.buffer and q.offset == 0
        and k.offset == heads * depth and v.offset == 2 * heads * depth, "expected packed model QKV")
    local packed = tensor.alias(q, { count }, { 1 }, 0, count):reshape({ batch, time, 3, heads, depth })
    local file = assert(io.open(path, "wb"))
    assert(file:write(format .. "\n",
        ("%d %d %d %d %d %.17g %u\n"):format(layer, batch, heads, time, depth, arguments[6] or 0, arguments[7] or 0)))
    sm.no_grad(function()
        write(file, packed)
        write(file, gradient)
    end)
    assert(file:close())
end

local function read(file, shape, device)
    local host = tensor.empty(shape, "cpu", "float32")
    local state = tensor.state(host)
    local size = state.count * 4
    local bytes = assert(file:read(size), "truncated attention fixture")
    assert(#bytes == size, "truncated attention fixture")
    ffi.copy(state.buffer.data, bytes, size)
    return device == "cpu" and host or host:to(device)
end

function fixture.load(path, device)
    assert(ffi.abi("le"), "attention fixture requires little-endian floats")
    local file = assert(io.open(path, "rb"))
    assert(file:read("*l") == format, "invalid attention fixture")
    local layer, batch, heads, time, depth, dropout, seed = file:read("*l"):match(
        "^(%d+) (%d+) (%d+) (%d+) (%d+) (%S+) (%d+)$")
    layer, batch, heads, time, depth = tonumber(layer), tonumber(batch), tonumber(heads), tonumber(time), tonumber(depth)
    dropout, seed = tonumber(dropout), tonumber(seed)
    assert(layer and heads > 0 and batch > 0 and time > 0 and depth == 64 and batch * heads * time <= 65535 * 4
        and dropout and dropout >= 0 and dropout < 1 and seed < 2^32, "invalid attention fixture dimensions or dropout")
    local packed = read(file, { batch, time, 3, heads, depth }, device)
    local gradient = read(file, { batch, heads, time, depth }, device)
    assert(file:read(1) == nil, "extra data after attention fixture")
    assert(file:close())
    return { layer = layer, time = time, heads = heads, inputs = fixture.inputs(packed),
        gradient = gradient, dropout = dropout > 0 and dropout or nil, seed = seed }
end

return fixture
