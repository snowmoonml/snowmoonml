-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local sm = require("snowmoon")
local check = require("tests.check")
local codec = require("snowmoon.core.codec")

local header = "Snowmoon checkpoint\0\1"
local function u64(value)
    local word = ffi.new("uint64_t[1]", value)
    return ffi.string(word, 8)
end
local function s(value)
    return u64(#value) .. value
end
local function read_bytes(bytes)
    local path = os.tmpname()
    local file = assert(io.open(path, "wb"))
    assert(file:write(bytes))
    assert(file:close())
    local ok, result = pcall(function()
        local input = assert(io.open(path, "rb"))
        local value = codec.read(input)
        input:close()
        return value
    end)
    os.remove(path)
    if not ok then error(result, 0) end
    return result
end
local function write_bytes(value)
    local path = os.tmpname()
    local file = assert(io.open(path, "wb"))
    codec.write(file, value)
    assert(file:close())
    local input = assert(io.open(path, "rb"))
    local bytes = input:read("*a")
    input:close()
    os.remove(path)
    return bytes
end

local tensor = sm.tensor({ 1.5, -2.25 }, { 2 }, { dtype = "float64" })
local flags = sm.tensor({ true, false }, { 2 }, { dtype = "bool" })
local identifiers = sm.tensor({ 3LL, 9007199254740993LL }, { 2 }, { dtype = "int64" })
local valid = write_bytes({
    model = {
        name = "compat", flag = true, count = 7, ratio = 0.125,
        nested = { 1, "two", false, -4.5 },
        weight = tensor, mask = flags, ids = identifiers,
    },
})
assert(valid:sub(1, #header) == header, "checkpoint header changed incompatibly")
local decoded = read_bytes(valid).model
assert(decoded.name == "compat" and decoded.flag == true and decoded.count == 7 and decoded.ratio == 0.125)
assert(decoded.nested[1] == 1 and decoded.nested[2] == "two" and decoded.nested[3] == false and decoded.nested[4] == -4.5)
check.tensor(decoded.weight, { 2 }, { 1.5, -2.25 }, 0)
assert(decoded.weight:dtype() == "float64")
check.tensor(decoded.mask:cast("float32"), { 2 }, { 1, 0 }, 0)
assert(decoded.mask:dtype() == "bool" and decoded.ids:get(2) == 9007199254740993LL)

check.fails("unsupported Snowmoon checkpoint format", function()
    read_bytes("X" .. header:sub(2) .. valid:sub(#header + 1))
end)
check.fails("unsupported Snowmoon checkpoint format", function()
    read_bytes(header:sub(1, -2) .. "\2" .. valid:sub(#header + 1))
end)
check.fails("truncated checkpoint", function() read_bytes(header:sub(1, 5)) end)
check.fails("trailing checkpoint data", function() read_bytes(valid .. "x") end)
check.fails("invalid checkpoint value tag", function() read_bytes(header .. "X") end)
check.fails("invalid checkpoint table key", function() read_bytes(header .. "M" .. u64(1) .. "+" .. "-") end)
check.fails("duplicate checkpoint table key", function()
    read_bytes(header .. "M" .. u64(2) .. "S" .. s("a") .. "+" .. "S" .. s("a") .. "-")
end)
check.fails("checkpoint size exceeds exact integer range", function()
    read_bytes(header .. "S" .. u64(9007199254740992ULL))
end)
check.fails("invalid checkpoint number", function() read_bytes(header .. "N" .. s("1e999")) end)
check.fails("invalid checkpoint number", function() read_bytes(header .. "N" .. s(string.rep("1", 33))) end)
check.fails("truncated checkpoint shape", function()
    read_bytes(header .. "T" .. s("float32") .. u64(2) .. u64(2))
end)
do
    local bad_path = os.tmpname()
    local bad_file = assert(io.open(bad_path, "wb"))
    assert(bad_file:write(header .. "S" .. s("not-a-map")))
    assert(bad_file:close())
    local module = sm.nn.Module(function() end):register_parameter("weight", sm.ones({ 2 }))
    check.fails("invalid checkpoint component map", function()
        sm.checkpoint.load(bad_path, { model = module })
    end)
    os.remove(bad_path)

    local path = os.tmpname()
    sm.checkpoint.save(path, { other = module }, { overwrite = true })
    check.fails("missing component model", function()
        sm.checkpoint.load(path, { model = module })
    end)
    local extra = sm.nn.Module(function() end):register_parameter("weight", sm.ones({ 2 }))
    sm.checkpoint.save(path, { other = module, extra = extra }, { overwrite = true })
    check.fails("unexpected component extra", function()
        sm.checkpoint.load(path, { other = module })
    end)
    os.remove(path)
end
check.fails("checkpoint state exceeds 32 levels or contains a cycle", function()
    local value = true
    for _ = 1, 33 do value = { next_value = value } end
    write_bytes(value)
end)
check.fails("checkpoint state exceeds 32 levels", function()
    local nested = "+"
    for _ = 1, 33 do nested = "M" .. u64(1) .. "S" .. s("k") .. nested end
    read_bytes(header .. nested)
end)

do
    local path = os.tmpname()
    local module = sm.nn.Module(function() end):register_parameter("weight", sm.tensor({ 4, 5 }, { 2 }))
    sm.checkpoint.save(path, { model = module }, { overwrite = true })
    local input = assert(io.open(path, "rb"))
    local saved = input:read("*a")
    input:close()
    assert(saved:sub(1, #header) == header)
    local loaded = sm.nn.Module(function() end):register_parameter("weight", sm.tensor({ 0, 0 }, { 2 }))
    sm.checkpoint.load(path, { model = loaded })
    check.tensor(loaded.weight, { 2 }, { 4, 5 }, 0)
    local bad_file = assert(io.open(path, "wb"))
    assert(bad_file:write(header:sub(1, -2) .. "\3"))
    assert(bad_file:close())
    local target = sm.nn.Module(function() end):register_parameter("weight", sm.tensor({ 7, 8 }, { 2 }))
    check.fails("unsupported Snowmoon checkpoint format", function()
        sm.checkpoint.load(path, { model = target })
    end)
    check.tensor(target.weight, { 2 }, { 7, 8 }, 0)
    os.remove(path)
end

do
    -- Every custom component validates in the prepare phase before any commit runs.
    local path = os.tmpname()
    local committed = false
    local first = {
        state_dict = function() return { value = 1 } end,
        prepare_load_state_dict = function(_, saved)
            assert(saved.value == 1)
            return function() committed = true end
        end,
    }
    local second = {
        state_dict = function() return { value = 1 } end,
        prepare_load_state_dict = function() error("invalid custom state") end,
    }
    sm.checkpoint.save(path, { first = first, second = second }, { overwrite = true })
    check.fails("invalid custom state", function() sm.checkpoint.load(path, { first = first, second = second }) end)
    assert(not committed, "validation failure must not commit an earlier custom component")

    -- A commit callback must apply staged state without failing; if it still raises,
    -- the error propagates and callers must treat the process as requiring a fresh
    -- restore rather than assuming partial application was rolled back.
    local failing = {
        state_dict = function() return { value = 1 } end,
        prepare_load_state_dict = function()
            return function() error("custom commit failure") end
        end,
    }
    sm.checkpoint.save(path, { failing = failing }, { overwrite = true })
    check.fails("custom commit failure", function() sm.checkpoint.load(path, { failing = failing }) end)
    os.remove(path)
end

print("PASS checkpoint format header, roundtrip values, malformed/version rejection, depth limits, and atomic load")
